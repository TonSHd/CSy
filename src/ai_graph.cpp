#include "ai_graph.hpp"
#include "ai_layers.hpp"
#include "ai_pool.hpp"
#include "resource.hpp"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <map>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace csy {
namespace aig {

std::size_t ModelSpec::current_width() const {
    return layers.empty() ? width : layers.back().out;
}

std::size_t ModelSpec::tap_width(std::size_t tap) const {
    return tap == 0 ? width : layers.at(tap - 1).out;
}

std::size_t ModelSpec::param_count() const {
    std::size_t count = 0;
    for (const LayerSpec& layer : layers) {
        if (layer.kind == LayerSpec::Dense) count += 2;
        else if (layer.kind == LayerSpec::Kernel) count += layer.param_sizes.size();
    }
    return count;
}

namespace {

enum class Op {
    Input, Target, Param, MatMul, MatMulTA, MatMulTB, AddBias, Act, ActGrad, Add, ColSum,
    MseLoss, CeLoss, MseGrad, CeGrad, Sgd, Layer, LayerBack, LayerParamGrad, LayerContextGrad, TokCeLoss, TokCeGrad
};

enum Phase { Forward = 0, Backward = 1, Update = 2 };

struct Node {
    Op op = Op::Input;
    int a = -1;
    int b = -1;
    std::size_t rows = 0;
    std::size_t cols = 0;
    aik::Act act = aik::Act::Linear;
    double scale = 1.0;
    int slot = -1;
    Phase phase = Forward;
    int layer = -1;
    int aux = 0;
    std::vector<int> params;
};

struct Graph {
    std::vector<Node> nodes;

    int add(const Node& node) {
        nodes.push_back(node);
        return static_cast<int>(nodes.size()) - 1;
    }

    int make(Op op, int a, int b, std::size_t rows, std::size_t cols, Phase phase) {
        Node node;
        node.op = op;
        node.a = a;
        node.b = b;
        node.rows = rows;
        node.cols = cols;
        node.phase = phase;
        return add(node);
    }
};

struct Built {
    Graph graph;
    int input = -1;
    int target = -1;
    int prediction = -1;
    int loss = -1;
    std::vector<int> params;
    std::vector<LayerSpec> kernels;
    int embedding = -1;
    std::vector<int> segment;
    int segment_count = 0;
};

// Tags every node added during its lifetime with a recompute segment (-1 for none).
struct SegmentTag {
    Built& built;
    std::size_t before;
    int segment;
    SegmentTag(Built& b, int s) : built(b), before(b.graph.nodes.size()), segment(s) {}
    ~SegmentTag() {
        const std::size_t now = built.graph.nodes.size();
        if (built.segment.size() < now) built.segment.resize(now, -1);
        for (std::size_t k = before; k < now; ++k) built.segment[k] = segment;
    }
};

void require_shape(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("ai::compile internal shape error in ") + what);
}

Built build_forward(const ModelSpec& spec, LossKind loss, Reduction reduction) {
    Built built;
    Graph& g = built.graph;
    const std::size_t batch = spec.batch;
    built.input = g.make(Op::Input, -1, -1, batch, spec.width, Forward);
    std::vector<int> taps{built.input};
    int current = built.input;
    int slot = 0;
    std::size_t previous_label = 0;
    for (const LayerSpec& layer : spec.layers) {
        if (layer.recompute != 0 && layer.recompute != previous_label) ++built.segment_count;
        previous_label = layer.recompute;
        SegmentTag tag(built, layer.recompute != 0 ? built.segment_count - 1 : -1);
        if (layer.kind == LayerSpec::Dense) {
            require_shape(g.nodes[current].cols == layer.in, "dense input");
            Node w;
            w.op = Op::Param;
            w.rows = layer.in;
            w.cols = layer.out;
            w.slot = slot++;
            const int wn = g.add(w);
            Node b;
            b.op = Op::Param;
            b.rows = 1;
            b.cols = layer.out;
            b.slot = slot++;
            const int bn = g.add(b);
            built.params.push_back(wn);
            built.params.push_back(bn);
            int z = g.make(Op::MatMul, current, wn, batch, layer.out, Forward);
            z = g.make(Op::AddBias, z, bn, batch, layer.out, Forward);
            if (layer.act != aik::Act::Linear) {
                Node act;
                act.op = Op::Act;
                act.a = z;
                act.rows = batch;
                act.cols = layer.out;
                act.act = layer.act;
                z = g.add(act);
            }
            current = z;
        } else if (layer.kind == LayerSpec::Kernel) {
            require_shape(g.nodes[current].cols == layer.in, "kernel input");
            Node n;
            n.op = Op::Layer;
            n.a = current;
            if (layer.op == KernelKind::CrossAttention) {
                require_shape(layer.geo.size() == kCrossGeoSize && layer.geo[5] < taps.size(), "cross-attention context tap");
                n.b = taps[layer.geo[5]];
                require_shape(g.nodes[n.b].cols == layer.geo[7], "cross-attention context width");
            }
            n.rows = batch;
            n.cols = layer.out;
            n.layer = static_cast<int>(built.kernels.size());
            for (const std::size_t size : layer.param_sizes) {
                Node p;
                p.op = Op::Param;
                p.rows = 1;
                p.cols = size;
                p.slot = slot++;
                const int id = g.add(p);
                built.params.push_back(id);
                n.params.push_back(id);
            }
            if (layer.op == KernelKind::Embedding || layer.op == KernelKind::Fusion) built.embedding = n.layer;
            built.kernels.push_back(layer);
            current = g.add(n);
        } else {
            const int other = taps.at(layer.tap);
            require_shape(g.nodes[other].cols == g.nodes[current].cols, "residual width");
            current = g.make(Op::Add, current, other, batch, g.nodes[current].cols, Forward);
        }
        taps.push_back(current);
    }
    built.prediction = current;
    const std::size_t out_width = g.nodes[current].cols;
    const double scale = reduction == Reduction::Mean ? 1.0 / static_cast<double>(batch) : 1.0;
    if (loss == LossKind::Mse) {
        built.target = g.make(Op::Target, -1, -1, batch, out_width, Forward);
        Node ls;
        ls.op = Op::MseLoss;
        ls.a = current;
        ls.b = built.target;
        ls.rows = 1;
        ls.cols = 1;
        ls.scale = scale;
        built.loss = g.add(ls);
    } else if (loss == LossKind::TokenCe) {
        const LayerSpec& head = spec.layers.back();
        require_shape(head.kind == LayerSpec::Kernel && head.op == KernelKind::TokenLinear && head.geo.size() >= 3,
                      "token loss head");
        const std::size_t tokens = head.geo[0];
        const std::size_t vocab = head.geo[2];
        require_shape(out_width == tokens * vocab, "token loss width");
        built.target = g.make(Op::Target, -1, -1, batch, tokens, Forward);
        Node ls;
        ls.op = Op::TokCeLoss;
        ls.a = current;
        ls.b = built.target;
        ls.rows = batch;
        ls.cols = out_width;
        ls.aux = static_cast<int>(vocab);
        ls.slot = reduction == Reduction::Mean ? 1 : 0;
        built.loss = g.add(ls);
    } else {
        built.target = g.make(Op::Target, -1, -1, batch, 1, Forward);
        Node ls;
        ls.op = Op::CeLoss;
        ls.a = current;
        ls.b = built.target;
        ls.rows = batch;
        ls.cols = out_width;
        ls.scale = scale;
        built.loss = g.add(ls);
    }
    built.segment.resize(g.nodes.size(), -1);
    return built;
}

std::vector<int> differentiate(Built& built) {
    Graph& g = built.graph;
    const std::size_t forward_count = g.nodes.size();
    std::vector<char> needs(forward_count, 0);
    for (std::size_t i = 0; i < forward_count; ++i) {
        const Node& node = g.nodes[i];
        if (node.op == Op::Param) needs[i] = 1;
        else if (node.op == Op::Input || node.op == Op::Target) needs[i] = 0;
        else if (node.op == Op::Layer) needs[i] = needs[node.a] || !node.params.empty() || (node.b >= 0 && needs[node.b]);
        else needs[i] = (node.a >= 0 && needs[node.a]) || (node.b >= 0 && needs[node.b]);
    }
    std::vector<int> grad(forward_count, -1);
    const auto accumulate = [&](int target, int contribution) {
        if (!needs[target]) return;
        if (grad[target] < 0) {
            grad[target] = contribution;
            return;
        }
        const Node& shape = g.nodes[target];
        grad[target] = g.make(Op::Add, grad[target], contribution, shape.rows, shape.cols, Backward);
    };
    for (int i = static_cast<int>(forward_count) - 1; i >= 0; --i) {
        const Node node = g.nodes[i];
        SegmentTag tag(built, built.segment[static_cast<std::size_t>(i)]);
        if (node.op == Op::MseLoss) {
            const Node pred = g.nodes[node.a];
            Node gr;
            gr.op = Op::MseGrad;
            gr.a = node.a;
            gr.b = node.b;
            gr.rows = pred.rows;
            gr.cols = pred.cols;
            gr.scale = node.scale;
            gr.phase = Backward;
            accumulate(node.a, g.add(gr));
            continue;
        }
        if (node.op == Op::CeLoss) {
            Node gr;
            gr.op = Op::CeGrad;
            gr.a = i;
            gr.b = node.b;
            gr.rows = node.rows;
            gr.cols = node.cols;
            gr.scale = node.scale;
            gr.phase = Backward;
            accumulate(node.a, g.add(gr));
            continue;
        }
        if (node.op == Op::TokCeLoss) {
            Node gr;
            gr.op = Op::TokCeGrad;
            gr.a = i;
            gr.b = node.b;
            gr.rows = node.rows;
            gr.cols = node.cols;
            gr.aux = node.aux;
            gr.slot = node.slot;
            gr.phase = Backward;
            accumulate(node.a, g.add(gr));
            continue;
        }
        if (grad[i] < 0) continue;
        const int upstream = grad[i];
        switch (node.op) {
            case Op::MatMul: {
                const Node a = g.nodes[node.a];
                const Node b = g.nodes[node.b];
                if (needs[node.a]) {
                    accumulate(node.a, g.make(Op::MatMulTB, upstream, node.b, a.rows, a.cols, Backward));
                }
                if (needs[node.b]) {
                    accumulate(node.b, g.make(Op::MatMulTA, node.a, upstream, b.rows, b.cols, Backward));
                }
                break;
            }
            case Op::AddBias: {
                accumulate(node.a, upstream);
                if (needs[node.b]) {
                    accumulate(node.b, g.make(Op::ColSum, upstream, -1, 1, node.cols, Backward));
                }
                break;
            }
            case Op::Act: {
                Node gr;
                gr.op = Op::ActGrad;
                gr.a = upstream;
                gr.b = i;
                gr.rows = node.rows;
                gr.cols = node.cols;
                gr.act = node.act;
                gr.phase = Backward;
                accumulate(node.a, g.add(gr));
                break;
            }
            case Op::Add: {
                accumulate(node.a, upstream);
                accumulate(node.b, upstream);
                break;
            }
            case Op::Layer: {
                const Node input = g.nodes[node.a];
                Node back;
                back.op = Op::LayerBack;
                back.a = upstream;
                back.b = i;
                back.rows = input.rows;
                back.cols = input.cols;
                const bool wants_context = node.b >= 0 && needs[node.b];
                back.aux = (needs[node.a] ? 1 : 0) | (wants_context ? 2 : 0);
                back.phase = Backward;
                const int back_id = g.add(back);
                if (needs[node.a]) accumulate(node.a, back_id);
                if (wants_context) {
                    const Node context = g.nodes[node.b];
                    Node cg;
                    cg.op = Op::LayerContextGrad;
                    cg.a = back_id;
                    cg.rows = context.rows;
                    cg.cols = context.cols;
                    cg.phase = Backward;
                    accumulate(node.b, g.add(cg));
                }
                for (std::size_t j = 0; j < node.params.size(); ++j) {
                    const Node param = g.nodes[node.params[j]];
                    Node pg;
                    pg.op = Op::LayerParamGrad;
                    pg.a = back_id;
                    pg.slot = static_cast<int>(j);
                    pg.rows = param.rows;
                    pg.cols = param.cols;
                    pg.phase = Backward;
                    accumulate(node.params[j], g.add(pg));
                }
                break;
            }
            default:
                break;
        }
    }
    std::vector<int> param_grads;
    for (std::size_t slot = 0; slot < built.params.size(); ++slot) {
        const int param = built.params[slot];
        if (grad[param] < 0) throw std::runtime_error("ai::compile internal error: a parameter receives no gradient");
        param_grads.push_back(grad[param]);
    }
    for (std::size_t slot = 0; slot < built.params.size(); ++slot) {
        Node sgd;
        sgd.op = Op::Sgd;
        sgd.a = built.params[slot];
        sgd.b = param_grads[slot];
        sgd.rows = g.nodes[sgd.a].rows;
        sgd.cols = g.nodes[sgd.a].cols;
        sgd.slot = static_cast<int>(slot);
        sgd.phase = Update;
        g.add(sgd);
    }
    built.segment.resize(g.nodes.size(), -1);
    return param_grads;
}

enum class StepKind { Dense, Delta, GemmTB, GemmTA, Add, ColSum, MseLoss, CeLoss, Sgd, LayerFwd, LayerBack, TokCeLoss, TokCeGrad };
enum class DeltaSource { Upstream, Mse, Ce };

constexpr std::size_t kBlockRows = 64;
constexpr std::size_t kChunkElements = 32768;

struct Step {
    StepKind kind = StepKind::Add;
    int a = -1;
    int b = -1;
    int c = -1;
    int out = -1;
    int out2 = -1;
    int out3 = -1;
    int param = -1;
    std::size_t m = 0;
    std::size_t n = 0;
    std::size_t k = 0;
    aik::Act act = aik::Act::Linear;
    double scale = 1.0;
    DeltaSource source = DeltaSource::Upstream;
    int layer = -1;
    int ctx = -1;
    int node = -1;
    std::vector<int> list_in;
    std::vector<int> list_out;
};

struct Buffer {
    enum Kind { Arena, Input, Target, Param } kind = Arena;
    std::size_t size = 0;
    int slot = -1;
    std::size_t offset = 0;
    int def = -1;
    int last = -1;
    int reused = -1;
    bool pinned = false;
};

struct Plan {
    std::vector<Step> steps;
    std::vector<Buffer> buffers;
    std::size_t arena = 0;
    std::size_t separate = 0;
    int input = -1;
    int target = -1;
    int prediction = -1;
    std::size_t forward_end = 0;
    std::size_t prediction_end = 0;
    std::vector<int> grad_buffers;
};

std::size_t round_up8(std::size_t count) { return (count + 7) / 8 * 8; }

void internal_check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("ai::compile internal error: ") + what);
}

bool reads_activations(StepKind kind) {
    return kind == StepKind::Delta || kind == StepKind::GemmTA || kind == StepKind::GemmTB || kind == StepKind::LayerBack;
}

// Activation checkpointing (a recompute segment). Before the first backward step that needs a recomputed segment's
// activations, the segment's forward steps are repeated into fresh buffers and every later step
// reads those copies. The original activations then die at the end of their forward use, so the
// memory planner can reuse their space.
void apply_recompute(Plan& plan, const Built& built) {
    if (built.segment_count == 0) return;
    const auto segment_of = [&](const Step& s) {
        return s.node >= 0 && static_cast<std::size_t>(s.node) < built.segment.size()
                   ? built.segment[static_cast<std::size_t>(s.node)]
                   : -1;
    };
    const std::size_t original_buffers = plan.buffers.size();
    std::vector<int> map(original_buffers, -1);
    std::vector<char> done(static_cast<std::size_t>(built.segment_count), 0);
    const auto remap = [&](int& id) {
        if (id >= 0 && static_cast<std::size_t>(id) < original_buffers && map[static_cast<std::size_t>(id)] >= 0) {
            id = map[static_cast<std::size_t>(id)];
        }
    };
    const auto remap_inputs = [&](Step& s) {
        remap(s.a);
        remap(s.b);
        remap(s.c);
        remap(s.ctx);
        remap(s.param);
        for (int& id : s.list_in) remap(id);
    };
    const auto redefine = [&](int& id) {
        if (id < 0) return;
        Buffer copy;
        copy.size = plan.buffers[static_cast<std::size_t>(id)].size;
        plan.buffers.push_back(copy);
        map[static_cast<std::size_t>(id)] = static_cast<int>(plan.buffers.size()) - 1;
        id = map[static_cast<std::size_t>(id)];
    };
    std::vector<Step> steps;
    steps.reserve(plan.steps.size() * 2);
    for (std::size_t index = 0; index < plan.steps.size(); ++index) {
        Step step = plan.steps[index];
        if (index >= plan.forward_end) {
            const int segment = segment_of(step);
            if (segment >= 0 && !done[static_cast<std::size_t>(segment)] && reads_activations(step.kind)) {
                done[static_cast<std::size_t>(segment)] = 1;
                for (std::size_t f = 0; f < plan.forward_end; ++f) {
                    if (segment_of(plan.steps[f]) != segment) continue;
                    Step copy = plan.steps[f];
                    remap_inputs(copy);
                    redefine(copy.out);
                    redefine(copy.out2);
                    redefine(copy.out3);
                    for (int& id : copy.list_out) redefine(id);
                    steps.push_back(std::move(copy));
                }
            }
            remap_inputs(step);
        }
        steps.push_back(std::move(step));
    }
    plan.steps = std::move(steps);
}

Plan lower(const Built& built, const std::vector<int>& param_grads, bool with_update) {
    const Graph& g = built.graph;
    const std::size_t count = g.nodes.size();
    std::vector<std::vector<int>> users(count);
    for (std::size_t i = 0; i < count; ++i) {
        const Node& node = g.nodes[i];
        if (node.a >= 0) users[node.a].push_back(static_cast<int>(i));
        if (node.b >= 0 && node.b != node.a) users[node.b].push_back(static_cast<int>(i));
    }
    Plan plan;
    std::vector<int> buf(count, -1);
    std::vector<char> absorbed(count, 0);

    const auto fresh = [&](std::size_t rows, std::size_t cols) {
        Buffer buffer;
        buffer.size = round_up8(rows * cols);
        plan.buffers.push_back(buffer);
        return static_cast<int>(plan.buffers.size()) - 1;
    };
    const auto external = [&](Buffer::Kind kind, int slot) {
        Buffer buffer;
        buffer.kind = kind;
        buffer.slot = slot;
        plan.buffers.push_back(buffer);
        return static_cast<int>(plan.buffers.size()) - 1;
    };
    const auto attach_column_sum = [&](Step& step, int sum_node) {
        const Node& sum = g.nodes[sum_node];
        int update = -1;
        if (with_update && users[sum_node].size() == 1 && g.nodes[users[sum_node][0]].op == Op::Sgd) {
            update = users[sum_node][0];
        }
        step.out2 = fresh(1, sum.cols);
        if (step.m > kBlockRows) step.out3 = fresh((step.m + kBlockRows - 1) / kBlockRows, sum.cols);
        if (update >= 0) {
            absorbed[update] = 1;
            step.param = buf[g.nodes[update].a];
            buf[sum_node] = -1;
        } else {
            buf[sum_node] = step.out2;
        }
    };

    bool seen_backward = false;
    for (std::size_t i = 0; i < count; ++i) {
        if (absorbed[i]) continue;
        const Node node = g.nodes[i];
        if (node.phase != Forward && !seen_backward) {
            seen_backward = true;
            plan.forward_end = plan.steps.size();
        }
        if (node.phase == Update && !with_update) continue;
        const int id = static_cast<int>(i);
        const std::size_t first_step = plan.steps.size();
        struct StepTag {
            Plan& plan;
            std::size_t first;
            int node;
            ~StepTag() {
                for (std::size_t k = first; k < plan.steps.size(); ++k) plan.steps[k].node = node;
            }
        } step_tag{plan, first_step, id};
        switch (node.op) {
            case Op::Input:
                buf[i] = external(Buffer::Input, -1);
                break;
            case Op::Target:
                buf[i] = external(Buffer::Target, -1);
                break;
            case Op::Param:
                buf[i] = external(Buffer::Param, node.slot);
                break;
            case Op::MatMul: {
                internal_check(users[i].size() == 1 && g.nodes[users[i][0]].op == Op::AddBias &&
                                   g.nodes[users[i][0]].a == id,
                               "a matmul is not followed by its bias");
                const int bias_node = users[i][0];
                absorbed[bias_node] = 1;
                int end = bias_node;
                aik::Act act = aik::Act::Linear;
                if (users[bias_node].size() == 1) {
                    const int next = users[bias_node][0];
                    if (g.nodes[next].op == Op::Act && g.nodes[next].a == bias_node) {
                        absorbed[next] = 1;
                        end = next;
                        act = g.nodes[next].act;
                    }
                }
                const Node& x = g.nodes[node.a];
                Step step;
                step.kind = StepKind::Dense;
                step.a = buf[node.a];
                step.b = buf[node.b];
                step.c = buf[g.nodes[bias_node].b];
                step.m = x.rows;
                step.k = x.cols;
                step.n = node.cols;
                step.act = act;
                step.out = fresh(node.rows, node.cols);
                buf[end] = step.out;
                plan.steps.push_back(step);
                break;
            }
            case Op::AddBias:
            case Op::Act:
                internal_check(false, "an unfused bias or activation node");
                break;
            case Op::Add: {
                Step step;
                step.kind = StepKind::Add;
                step.a = buf[node.a];
                step.b = buf[node.b];
                step.m = node.rows;
                step.n = node.cols;
                step.out = fresh(node.rows, node.cols);
                buf[i] = step.out;
                plan.steps.push_back(step);
                break;
            }
            case Op::MseLoss: {
                const Node& pred = g.nodes[node.a];
                Step step;
                step.kind = StepKind::MseLoss;
                step.a = buf[node.a];
                step.b = buf[node.b];
                step.m = pred.rows;
                step.n = pred.cols;
                step.scale = node.scale;
                plan.steps.push_back(step);
                break;
            }
            case Op::CeLoss: {
                Step step;
                step.kind = StepKind::CeLoss;
                step.a = buf[node.a];
                step.b = buf[node.b];
                step.m = node.rows;
                step.n = node.cols;
                step.scale = node.scale;
                step.out = fresh(node.rows, node.cols);
                buf[i] = step.out;
                plan.steps.push_back(step);
                break;
            }
            case Op::TokCeLoss:
            case Op::TokCeGrad: {
                Step step;
                step.kind = node.op == Op::TokCeLoss ? StepKind::TokCeLoss : StepKind::TokCeGrad;
                step.a = buf[node.a];
                step.b = buf[node.b];
                step.m = node.rows;
                step.n = node.cols;
                step.k = static_cast<std::size_t>(node.aux);
                step.scale = node.slot ? 1.0 : 0.0;
                step.out = fresh(node.rows, node.cols);
                buf[i] = step.out;
                plan.steps.push_back(step);
                break;
            }
            case Op::MseGrad:
            case Op::CeGrad:
            case Op::ActGrad: {
                Step step;
                step.kind = StepKind::Delta;
                step.m = node.rows;
                step.n = node.cols;
                int end = id;
                if (node.op == Op::ActGrad) {
                    step.source = DeltaSource::Upstream;
                    step.a = buf[node.a];
                    step.act = node.act;
                    step.c = buf[node.b];
                } else {
                    step.source = node.op == Op::MseGrad ? DeltaSource::Mse : DeltaSource::Ce;
                    step.a = buf[node.a];
                    step.b = buf[node.b];
                    step.scale = node.scale;
                    if (users[i].size() == 1 && g.nodes[users[i][0]].op == Op::ActGrad &&
                        g.nodes[users[i][0]].a == id) {
                        const int next = users[i][0];
                        absorbed[next] = 1;
                        end = next;
                        step.act = g.nodes[next].act;
                        step.c = buf[g.nodes[next].b];
                    }
                }
                internal_check(step.act == aik::Act::Linear || step.c >= 0, "an activation gradient has no output");
                step.out = fresh(node.rows, node.cols);
                buf[end] = step.out;
                for (int user : users[end]) {
                    if (g.nodes[user].op == Op::ColSum && g.nodes[user].a == end) {
                        absorbed[user] = 1;
                        attach_column_sum(step, user);
                        break;
                    }
                }
                plan.steps.push_back(step);
                break;
            }
            case Op::ColSum: {
                const Node& source = g.nodes[node.a];
                Step step;
                step.kind = StepKind::ColSum;
                step.a = buf[node.a];
                step.m = source.rows;
                step.n = source.cols;
                attach_column_sum(step, id);
                plan.steps.push_back(step);
                break;
            }
            case Op::MatMulTB: {
                const Node& a = g.nodes[node.a];
                const Node& b = g.nodes[node.b];
                Step step;
                step.kind = StepKind::GemmTB;
                step.a = buf[node.a];
                step.b = buf[node.b];
                step.m = a.rows;
                step.n = b.rows;
                step.k = a.cols;
                step.out = fresh(node.rows, node.cols);
                buf[i] = step.out;
                plan.steps.push_back(step);
                break;
            }
            case Op::MatMulTA: {
                const Node& a = g.nodes[node.a];
                const Node& b = g.nodes[node.b];
                Step step;
                step.kind = StepKind::GemmTA;
                step.a = buf[node.a];
                step.b = buf[node.b];
                step.m = a.cols;
                step.n = b.cols;
                step.k = a.rows;
                step.out = fresh(node.rows, node.cols);
                buf[i] = step.out;
                if (with_update && users[i].size() == 1 && g.nodes[users[i][0]].op == Op::Sgd) {
                    const int update = users[i][0];
                    const int param_node = g.nodes[update].a;
                    bool safe = true;
                    for (int user : users[param_node]) {
                        if (user != update && user > id) safe = false;
                    }
                    if (safe) {
                        absorbed[update] = 1;
                        step.param = buf[param_node];
                    }
                }
                plan.steps.push_back(step);
                break;
            }
            case Op::Layer: {
                Step step;
                step.kind = StepKind::LayerFwd;
                step.layer = node.layer;
                step.a = buf[node.a];
                step.ctx = node.b >= 0 ? buf[node.b] : -1;
                step.m = node.rows;
                step.n = node.cols;
                for (const int p : node.params) step.list_in.push_back(buf[p]);
                step.out = fresh(node.rows, node.cols);
                buf[i] = step.out;
                plan.steps.push_back(step);
                break;
            }
            case Op::LayerBack: {
                const Node& forward_node = g.nodes[node.b];
                Step step;
                step.kind = StepKind::LayerBack;
                step.layer = forward_node.layer;
                step.a = buf[node.a];
                step.b = buf[forward_node.a];
                step.c = buf[node.b];
                step.ctx = forward_node.b >= 0 ? buf[forward_node.b] : -1;
                step.m = node.rows;
                step.n = node.cols;
                for (const int p : forward_node.params) step.list_in.push_back(buf[p]);
                step.out = (node.aux & 1) ? fresh(node.rows, node.cols) : -1;
                buf[i] = step.out;
                for (const int user : users[i]) {
                    if (g.nodes[user].op != Op::LayerContextGrad) continue;
                    step.out2 = fresh(g.nodes[user].rows, g.nodes[user].cols);
                    buf[user] = step.out2;
                }
                internal_check(((node.aux & 2) != 0) == (step.out2 >= 0), "a context gradient has no buffer");
                step.list_out.assign(forward_node.params.size(), -1);
                for (const int user : users[i]) {
                    if (g.nodes[user].op != Op::LayerParamGrad) continue;
                    const Node& pg = g.nodes[user];
                    const int grad_buffer = fresh(pg.rows, pg.cols);
                    step.list_out[static_cast<std::size_t>(pg.slot)] = grad_buffer;
                    buf[user] = grad_buffer;
                }
                for (const int id_out : step.list_out) internal_check(id_out >= 0, "a layer gradient has no buffer");
                plan.steps.push_back(step);
                break;
            }
            case Op::LayerParamGrad:
            case Op::LayerContextGrad:
                break;
            case Op::Sgd: {
                Step step;
                step.kind = StepKind::Sgd;
                step.a = buf[node.a];
                step.b = buf[node.b];
                step.m = node.rows;
                step.n = node.cols;
                plan.steps.push_back(step);
                break;
            }
        }
    }
    if (!seen_backward) plan.forward_end = plan.steps.size();
    plan.input = buf[built.input];
    plan.target = buf[built.target];
    plan.prediction = buf[built.prediction];
    internal_check(plan.prediction >= 0, "the prediction has no buffer");
    if (!with_update) {
        for (std::size_t slot = 0; slot < param_grads.size(); ++slot) {
            const int id = buf[param_grads[slot]];
            internal_check(id >= 0, "a gradient has no buffer");
            plan.buffers[id].pinned = true;
            plan.grad_buffers.push_back(id);
        }
    }
    apply_recompute(plan, built);
    return plan;
}

void step_buffers(const Step& s, std::vector<int>& in, std::vector<int>& out) {
    in.clear();
    out.clear();
    switch (s.kind) {
        case StepKind::Dense:
            in = {s.a, s.b, s.c};
            out = {s.out};
            break;
        case StepKind::GemmTB:
        case StepKind::GemmTA:
        case StepKind::Add:
            in = {s.a, s.b};
            out = {s.out};
            break;
        case StepKind::Delta:
            in = {s.a, s.b, s.c};
            out = {s.out, s.out2, s.out3};
            break;
        case StepKind::ColSum:
            in = {s.a};
            out = {s.out2, s.out3};
            break;
        case StepKind::MseLoss:
            in = {s.a, s.b};
            break;
        case StepKind::CeLoss:
        case StepKind::TokCeLoss:
        case StepKind::TokCeGrad:
            in = {s.a, s.b};
            out = {s.out};
            break;
        case StepKind::Sgd:
            in = {s.a, s.b};
            break;
        case StepKind::LayerFwd:
            in = {s.a, s.ctx};
            out = {s.out};
            in.insert(in.end(), s.list_in.begin(), s.list_in.end());
            break;
        case StepKind::LayerBack:
            in = {s.a, s.b, s.c, s.ctx};
            out = {s.out, s.out2};
            in.insert(in.end(), s.list_in.begin(), s.list_in.end());
            out.insert(out.end(), s.list_out.begin(), s.list_out.end());
            break;
    }
}

bool allows_in_place(const Step& s) {
    return s.kind == StepKind::Add || s.kind == StepKind::Delta;
}

class FreeList {
public:
    std::size_t allocate(std::size_t size, std::size_t& top) {
        for (auto it = blocks_.begin(); it != blocks_.end(); ++it) {
            if (it->second >= size) {
                const std::size_t offset = it->first;
                const std::size_t rest = it->second - size;
                blocks_.erase(it);
                if (rest) blocks_[offset + size] = rest;
                return offset;
            }
        }
        if (!blocks_.empty()) {
            const auto last = std::prev(blocks_.end());
            if (last->first + last->second == top) {
                const std::size_t offset = last->first;
                blocks_.erase(last);
                top = offset + size;
                return offset;
            }
        }
        const std::size_t offset = top;
        top += size;
        return offset;
    }

    void release(std::size_t offset, std::size_t size) {
        auto next = blocks_.lower_bound(offset);
        if (next != blocks_.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second == offset) {
                offset = prev->first;
                size += prev->second;
                blocks_.erase(prev);
            }
        }
        if (next != blocks_.end() && offset + size == next->first) {
            size += next->second;
            blocks_.erase(next);
        }
        blocks_[offset] = size;
    }

private:
    std::map<std::size_t, std::size_t> blocks_;
};

void plan_memory(Plan& plan) {
    const int total = static_cast<int>(plan.steps.size());
    std::vector<int> in, out;
    for (int i = 0; i < total; ++i) {
        step_buffers(plan.steps[i], in, out);
        for (int id : in) {
            if (id >= 0 && plan.buffers[id].kind == Buffer::Arena) plan.buffers[id].last = std::max(plan.buffers[id].last, i);
        }
        for (int id : out) {
            if (id < 0) continue;
            plan.buffers[id].def = i;
            plan.buffers[id].last = std::max(plan.buffers[id].last, i);
        }
    }
    for (Buffer& b : plan.buffers) {
        if (b.kind == Buffer::Arena && b.pinned) b.last = total;
    }
    FreeList free_list;
    std::size_t top = 0;
    std::vector<char> given(plan.buffers.size(), 0);
    plan.separate = 0;
    for (const Buffer& b : plan.buffers) {
        if (b.kind == Buffer::Arena) plan.separate += b.size;
    }
    for (int i = 0; i < total; ++i) {
        const Step& s = plan.steps[i];
        step_buffers(s, in, out);
        for (std::size_t slot = 0; slot < out.size(); ++slot) {
            const int oid = out[slot];
            if (oid < 0) continue;
            Buffer& ob = plan.buffers[oid];
            bool placed = false;
            if (slot == 0 && allows_in_place(s)) {
                for (int iid : in) {
                    if (iid < 0) continue;
                    Buffer& ib = plan.buffers[iid];
                    if (ib.kind == Buffer::Arena && !ib.pinned && !given[iid] && ib.last == i && ib.size == ob.size) {
                        ob.offset = ib.offset;
                        ob.reused = iid;
                        given[iid] = 1;
                        placed = true;
                        break;
                    }
                }
            }
            if (!placed) ob.offset = free_list.allocate(ob.size, top);
        }
        for (std::size_t q = 0; q < in.size(); ++q) {
            const int iid = in[q];
            if (iid < 0) continue;
            bool repeated = false;
            for (std::size_t r = 0; r < q; ++r) repeated = repeated || in[r] == iid;
            const Buffer& ib = plan.buffers[iid];
            if (repeated || ib.kind != Buffer::Arena || ib.pinned || given[iid] || ib.last != i) continue;
            free_list.release(ib.offset, ib.size);
            given[iid] = 2;
        }
        for (int oid : out) {
            if (oid < 0) continue;
            const Buffer& ob = plan.buffers[oid];
            if (ob.last == i && !ob.pinned && !given[oid]) {
                free_list.release(ob.offset, ob.size);
                given[oid] = 2;
            }
        }
    }
    plan.arena = top;
    for (std::size_t x = 0; x < plan.buffers.size(); ++x) {
        const Buffer& bx = plan.buffers[x];
        if (bx.kind != Buffer::Arena || bx.def < 0) continue;
        for (std::size_t y = x + 1; y < plan.buffers.size(); ++y) {
            const Buffer& by = plan.buffers[y];
            if (by.kind != Buffer::Arena || by.def < 0) continue;
            const bool overlap = bx.offset < by.offset + by.size && by.offset < bx.offset + bx.size;
            if (!overlap) continue;
            bool fine = bx.last < by.def || by.last < bx.def;
            if (!fine) {
                fine = (by.reused == static_cast<int>(x) && bx.last == by.def) ||
                       (bx.reused == static_cast<int>(y) && by.last == bx.def);
            }
            internal_check(fine, "the buffer plan overlaps two live buffers");
        }
    }
    plan.prediction_end = static_cast<std::size_t>(plan.buffers[plan.prediction].def) + 1;
}

template <DeltaSource SRC, aik::Act ACT>
void delta_kernel(const Step& s, std::size_t r0, std::size_t r1, double* out, const double* a, const double* b,
                  const double* y, double* sums) {
    const std::size_t cols = s.n;
    for (std::size_t r = r0; r < r1; ++r) {
        std::size_t label = 0;
        if constexpr (SRC == DeltaSource::Ce) label = static_cast<std::size_t>(b[r]);
        for (std::size_t j = 0; j < cols; ++j) {
            const std::size_t idx = r * cols + j;
            double g;
            if constexpr (SRC == DeltaSource::Upstream) g = a[idx];
            else if constexpr (SRC == DeltaSource::Mse) g = (a[idx] - b[idx]) * s.scale;
            else g = (a[idx] - (j == label ? 1.0 : 0.0)) * s.scale;
            double d;
            if constexpr (ACT == aik::Act::Relu) d = g * (y[idx] > 0.0 ? 1.0 : 0.0);
            else if constexpr (ACT == aik::Act::Sigmoid) d = g * (y[idx] * (1.0 - y[idx]));
            else if constexpr (ACT == aik::Act::Tanh) d = g * (1.0 - y[idx] * y[idx]);
            else d = g;
            out[idx] = d;
            if (sums) sums[j] += d;
        }
    }
}

template <DeltaSource SRC>
void delta_dispatch(const Step& s, std::size_t r0, std::size_t r1, double* out, const double* a, const double* b,
                    const double* y, double* sums) {
    switch (s.act) {
        case aik::Act::Linear: delta_kernel<SRC, aik::Act::Linear>(s, r0, r1, out, a, b, y, sums); break;
        case aik::Act::Relu: delta_kernel<SRC, aik::Act::Relu>(s, r0, r1, out, a, b, y, sums); break;
        case aik::Act::Sigmoid: delta_kernel<SRC, aik::Act::Sigmoid>(s, r0, r1, out, a, b, y, sums); break;
        case aik::Act::Tanh: delta_kernel<SRC, aik::Act::Tanh>(s, r0, r1, out, a, b, y, sums); break;
    }
}

template <class F>
void for_blocks(std::size_t blocks, std::size_t work, unsigned threads, F&& body) {
    const unsigned use = aik::usable_threads(threads, static_cast<double>(work));
    if (use <= 1 || blocks < 2) {
        for (std::size_t b = 0; b < blocks; ++b) body(b);
        return;
    }
    aik::parallel_for(blocks, std::min<std::size_t>(use, blocks), body);
}

void combine_blocks(const double* partial, std::size_t blocks, std::size_t cols, double* sums) {
    if (partial == sums) return;
    for (std::size_t j = 0; j < cols; ++j) {
        double sum = partial[j];
        for (std::size_t b = 1; b < blocks; ++b) sum += partial[b * cols + j];
        sums[j] = sum;
    }
}

struct Profile {
    bool enabled = false;
    unsigned threads = 0;
    double seconds[13] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    unsigned long long calls[13] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

    Profile() {
        const char* env = std::getenv("CSY_AI_PROFILE");
        enabled = env && *env && std::string(env) != "0";
    }

    ~Profile() {
        if (!enabled) return;
        double total = 0.0;
        for (const double v : seconds) total += v;
        if (total <= 0.0) return;
        static const char* names[13] = {"dense", "delta", "gemm_tb", "gemm_ta", "add", "colsum", "mse_loss", "ce_loss", "sgd", "layer_fwd", "layer_bwd", "token_ce_loss", "token_ce_grad"};
        std::fprintf(stderr, "[csy] ai profile: %.3f s in training steps, %u threads\n", total, threads);
        for (int i = 0; i < 13; ++i) {
            if (calls[i] == 0) continue;
            std::fprintf(stderr, "      %-9s %8.3f s  %5.1f%%  %10llu calls\n", names[i], seconds[i], 100.0 * seconds[i] / total, calls[i]);
        }
    }
};

Profile& profile() {
    static Profile instance;
    return instance;
}

class Program final : public Compiled {
public:
    Program(Built built, std::vector<int> param_grads, LossKind loss_kind, const std::vector<double*>& params, bool lean)
        : built_(std::move(built)), loss_kind_(loss_kind), params_(params) {
        step_plan_ = lower(built_, param_grads, true);
        grad_plan_ = lower(built_, param_grads, false);
        plan_memory(step_plan_);
        plan_memory(grad_plan_);
        batch_ = built_.graph.nodes[built_.input].rows;
        std::size_t scratch = 0;
        for (const LayerSpec& kernel : built_.kernels) {
            layers_.push_back(make_layer(kernel, batch_));
            scratch += layers_.back()->scratch_doubles();
            if (layers_.back()->stochastic() || layers_.back()->state_size() > 0) has_state_ = true;
        }
        if (scratch > 0) res::require_headroom("ai::compile", scratch * sizeof(double));
        arena_doubles_ = std::max(step_plan_.arena, grad_plan_.arena);
        separate_doubles_ = std::max(step_plan_.separate, grad_plan_.separate);
        if (!lean) ensure_arena();
    }

    void ensure_arena() {
        if (resolved_) return;
        const std::size_t bytes = arena_doubles_ * sizeof(double);
        if (arena_doubles_ > 0) {
            res::require_headroom("ai::compile", bytes);
            void* memory = std::aligned_alloc(64, (bytes + 63) / 64 * 64);
            if (!memory) {
                throw std::runtime_error("ai::compile could not allocate " + std::to_string(bytes) +
                                         " bytes for the training step");
            }
            arena_ = static_cast<double*>(memory);
        }
        resolve(step_plan_, step_pointers_, params_);
        resolve(grad_plan_, grad_pointers_, params_);
        resolved_ = true;
    }

    ~Program() override { std::free(arena_); }

    std::size_t input_size() const override {
        const Node& n = built_.graph.nodes[built_.input];
        return n.rows * n.cols;
    }
    std::size_t target_size() const override {
        const Node& n = built_.graph.nodes[built_.target];
        return n.rows * n.cols;
    }
    std::size_t output_size() const override {
        const Node& n = built_.graph.nodes[built_.prediction];
        return n.rows * n.cols;
    }
    std::size_t param_count() const override { return built_.params.size(); }
    std::size_t param_size(std::size_t slot) const override {
        const Node& n = built_.graph.nodes[built_.params.at(slot)];
        return n.rows * n.cols;
    }
    std::size_t node_count() const override { return built_.graph.nodes.size(); }

    PlanInfo info() const override {
        PlanInfo result;
        result.nodes = built_.graph.nodes.size();
        result.steps = step_plan_.steps.size();
        for (const Buffer& b : step_plan_.buffers) {
            if (b.kind == Buffer::Arena) ++result.buffers;
        }
        result.arena_bytes = arena_doubles_ * sizeof(double);
        result.separate_bytes = separate_doubles_ * sizeof(double);
        return result;
    }

    void check_target(const double* target) const override {
        if (loss_kind_ == LossKind::TokenCe) {
            const Node& t = built_.graph.nodes[built_.target];
            const std::size_t vocab = built_.graph.nodes[built_.prediction].cols / t.cols;
            const std::size_t count = t.rows * t.cols;
            for (std::size_t i = 0; i < count; ++i) {
                const double v = target[i];
                if (!(std::isfinite(v) && v == std::floor(v) && v < static_cast<double>(vocab))) {
                    throw std::invalid_argument("target " + format_number(v) + " at position " + std::to_string(i) +
                                                " is not a token id below " + std::to_string(vocab) +
                                                " (use a negative id to skip a position)");
                }
            }
            return;
        }
        if (loss_kind_ != LossKind::SoftmaxCe) return;
        const std::size_t classes = built_.graph.nodes[built_.prediction].cols;
        for (std::size_t r = 0; r < batch_; ++r) {
            const double v = target[r];
            if (!(v >= 0.0 && v < static_cast<double>(classes) && v == std::floor(v))) {
                throw std::invalid_argument("label " + format_number(v) + " at row " + std::to_string(r) +
                                            " is not a class index in 0.." + std::to_string(classes - 1));
            }
        }
    }

    double loss(const double* input, const double* target, unsigned threads) override {
        train_mode_ = false;
        std::vector<double*>& table = forward_table();
        bind(step_plan_, table, prepare_input(input), target);
        run(step_plan_, table, step_plan_.forward_end, 0.0, threads);
        return loss_value_;
    }

    double loss_train(const double* input, const double* target, unsigned threads) override {
        train_mode_ = true;
        std::vector<double*>& table = forward_table();
        bind(step_plan_, table, prepare_input(input), target);
        run(step_plan_, table, step_plan_.forward_end, 0.0, threads);
        train_mode_ = false;
        return loss_value_;
    }

    const double* forward(const double* input, unsigned threads) override {
        train_mode_ = false;
        std::vector<double*>& table = forward_table();
        bind(step_plan_, table, prepare_input(input), nullptr);
        run(step_plan_, table, step_plan_.prediction_end, 0.0, threads);
        return table[step_plan_.prediction];
    }

    double step(const double* input, const double* target, double learning_rate, unsigned threads) override {
        if (precision_ != Precision::F64) return mixed_step(input, target, learning_rate, threads);
        train_mode_ = true;
        bind(step_plan_, step_pointers_, input, target);
        run(step_plan_, step_pointers_, step_plan_.steps.size(), learning_rate, threads);
        commit();
        return loss_value_;
    }

    void set_precision(Precision format, const PrecisionOptions& options) override {
        ensure_arena();
        precision_ = format;
        info_ = PrecisionInfo{};
        info_.format = format;
        working_.clear();
        work_params_.clear();
        mixed_step_pointers_.clear();
        mixed_grad_pointers_.clear();
        input_copy_.clear();
        scale_active_ = 1.0;
        if (format == Precision::F64) return;
        for (std::size_t slot = 0; slot < params_.size(); ++slot) {
            working_.emplace_back(param_size(slot), 0.0);
        }
        for (auto& copy : working_) work_params_.push_back(copy.data());
        resolve(step_plan_, mixed_step_pointers_, work_params_);
        resolve(grad_plan_, mixed_grad_pointers_, work_params_);
        scaling_ = format == Precision::FP16 || options.loss_scale > 0.0 || options.dynamic > 0;
        info_.dynamic = options.dynamic >= 0 ? options.dynamic > 0 : format == Precision::FP16;
        info_.loss_scale = options.loss_scale > 0.0 ? options.loss_scale : (format == Precision::FP16 ? 65536.0 : 1.0);
        growth_interval_ = std::max<std::size_t>(1, options.growth_interval);
    }

    PrecisionInfo precision_info() const override { return info_; }

    void commit() override {
        for (auto& layer : layers_) layer->commit();
        ++stream_;
    }

    std::size_t state_size() const override {
        if (!has_state_) return 0;
        std::size_t total = 1;
        for (const auto& layer : layers_) total += layer->state_size();
        return total;
    }

    void export_state(std::vector<double>& out) const override {
        out.assign(state_size(), 0.0);
        if (out.empty()) return;
        out[0] = static_cast<double>(stream_);
        std::size_t at = 1;
        for (const auto& layer : layers_) {
            layer->export_state(out.data() + at);
            at += layer->state_size();
        }
    }

    void import_state(const std::vector<double>& in) override {
        if (in.size() != state_size() || in.empty()) throw std::runtime_error("ai::restore layer state does not match the model");
        const double stream = in[0];
        if (!(stream >= 0.0) || stream != std::floor(stream) || stream > 9007199254740991.0) {
            throw std::runtime_error("ai::restore layer state holds an invalid step counter");
        }
        for (const double v : in) {
            if (!std::isfinite(v)) throw std::runtime_error("ai::restore layer state holds a non-finite value");
        }
        stream_ = static_cast<std::uint64_t>(stream);
        std::size_t at = 1;
        for (auto& layer : layers_) {
            layer->import_state(in.data() + at);
            at += layer->state_size();
        }
    }

    void check_input(const double* input) const override {
        if (built_.embedding >= 0) layers_[static_cast<std::size_t>(built_.embedding)]->check_input(input);
    }

    double grads(const double* input, const double* target, unsigned threads,
                 std::vector<std::vector<double>>& out) override {
        if (precision_ != Precision::F64) {
            const double used = mixed_backward(input, target, threads);
            out.clear();
            for (std::size_t slot = 0; slot < grad_plan_.grad_buffers.size(); ++slot) {
                const double* g = mixed_grad_pointers_[grad_plan_.grad_buffers[slot]];
                out.emplace_back(g, g + param_size(slot));
                for (double& v : out.back()) v /= used;
            }
            return loss_value_;
        }
        train_mode_ = true;
        bind(grad_plan_, grad_pointers_, input, target);
        run(grad_plan_, grad_pointers_, grad_plan_.steps.size(), 0.0, threads);
        out.clear();
        for (std::size_t slot = 0; slot < grad_plan_.grad_buffers.size(); ++slot) {
            const double* g = grad_pointers_[grad_plan_.grad_buffers[slot]];
            out.emplace_back(g, g + param_size(slot));
        }
        return loss_value_;
    }

private:
    std::vector<double*>& forward_table() {
        if (precision_ == Precision::F64) return step_pointers_;
        refresh_working();
        return mixed_step_pointers_;
    }

    void refresh_working() {
        for (std::size_t slot = 0; slot < params_.size(); ++slot) {
            const double* master = params_[slot];
            double* working = working_[slot].data();
            const std::size_t n = working_[slot].size();
            for (std::size_t i = 0; i < n; ++i) working[i] = round_value(precision_, master[i]);
        }
    }

    // Inputs are rounded to the format unless the model reads token ids.
    const double* prepare_input(const double* input) {
        if (precision_ == Precision::F64 || built_.embedding >= 0) return input;
        const std::size_t n = input_size();
        input_copy_.assign(input, input + n);
        round_buffer(input_copy_.data(), n, precision_);
        return input_copy_.data();
    }

    bool gradients_finite() const {
        if (!std::isfinite(loss_value_)) return false;
        for (std::size_t slot = 0; slot < grad_plan_.grad_buffers.size(); ++slot) {
            const double* g = mixed_grad_pointers_[grad_plan_.grad_buffers[slot]];
            const std::size_t n = working_[slot].size();
            for (std::size_t i = 0; i < n; ++i) {
                if (!std::isfinite(g[i])) return false;
            }
        }
        return true;
    }

    // Runs forward and backward in the reduced format with a scaled loss gradient. On an overflow the
    // scale is halved and the pass repeats. Returns the scale that produced the gradients in the buffers.
    double mixed_backward(const double* input, const double* target, unsigned threads) {
        train_mode_ = true;
        refresh_working();
        bind(grad_plan_, mixed_grad_pointers_, prepare_input(input), target);
        for (;;) {
            scale_active_ = info_.loss_scale;
            run(grad_plan_, mixed_grad_pointers_, grad_plan_.steps.size(), 0.0, threads);
            scale_active_ = 1.0;
            last_finite_ = !scaling_ || gradients_finite();
            if (last_finite_) break;
            ++info_.overflow_retries;
            if (!info_.dynamic || info_.loss_scale <= 1.0) break;
            info_.loss_scale = std::max(1.0, info_.loss_scale * 0.5);
            info_.good_steps = 0;
        }
        const double used = info_.loss_scale;
        if (last_finite_ && info_.dynamic && ++info_.good_steps >= growth_interval_) {
            info_.loss_scale = std::min(16777216.0, info_.loss_scale * 2.0);
            info_.good_steps = 0;
        }
        return used;
    }

    double mixed_step(const double* input, const double* target, double rate, unsigned threads) {
        const double used = mixed_backward(input, target, threads);
        if (last_finite_) {
            for (std::size_t slot = 0; slot < grad_plan_.grad_buffers.size(); ++slot) {
                const double* g = mixed_grad_pointers_[grad_plan_.grad_buffers[slot]];
                double* master = params_[slot];
                const std::size_t n = working_[slot].size();
                for (std::size_t i = 0; i < n; ++i) master[i] -= rate * (g[i] / used);
            }
        } else {
            ++info_.skipped_steps;
        }
        commit();
        return loss_value_;
    }

    void quantize_outputs(const Plan& plan, const Step& s, const std::vector<double*>& ptr) {
        if (s.kind == StepKind::MseLoss || s.kind == StepKind::CeLoss || s.kind == StepKind::TokCeLoss) return;
        const auto round_one = [&](int id) {
            if (id < 0) return;
            const Buffer& b = plan.buffers[static_cast<std::size_t>(id)];
            if (b.kind != Buffer::Arena || !ptr[static_cast<std::size_t>(id)]) return;
            round_buffer(ptr[static_cast<std::size_t>(id)], b.size, precision_);
        };
        round_one(s.out);
        round_one(s.out2);
        for (const int id : s.list_out) round_one(id);
    }

    static std::string format_number(double v) {
        char text[64];
        std::snprintf(text, sizeof(text), "%.17g", v);
        return text;
    }

    void resolve(const Plan& plan, std::vector<double*>& pointers, const std::vector<double*>& params) {
        pointers.assign(plan.buffers.size(), nullptr);
        for (std::size_t i = 0; i < plan.buffers.size(); ++i) {
            const Buffer& b = plan.buffers[i];
            if (b.kind == Buffer::Arena) pointers[i] = arena_ + b.offset;
            else if (b.kind == Buffer::Param) pointers[i] = params.at(static_cast<std::size_t>(b.slot));
        }
    }

    void bind(const Plan& plan, std::vector<double*>& pointers, const double* input, const double* target) {
        ensure_arena();
        pointers[plan.input] = const_cast<double*>(input);
        pointers[plan.target] = const_cast<double*>(target);
    }

    void run(const Plan& plan, const std::vector<double*>& ptr, std::size_t end, double rate, unsigned threads) {
        ensure_arena();
        Profile& prof = profile();
        if (!prof.enabled) {
            for (std::size_t i = 0; i < end; ++i) {
                execute(plan.steps[i], ptr, rate, threads);
                if (precision_ != Precision::F64) quantize_outputs(plan, plan.steps[i], ptr);
            }
            return;
        }
        prof.threads = threads;
        for (std::size_t i = 0; i < end; ++i) {
            const Step& step = plan.steps[i];
            const auto t0 = std::chrono::steady_clock::now();
            execute(step, ptr, rate, threads);
            if (precision_ != Precision::F64) quantize_outputs(plan, step, ptr);
            const auto t1 = std::chrono::steady_clock::now();
            const int kind = static_cast<int>(step.kind);
            prof.seconds[kind] += std::chrono::duration<double>(t1 - t0).count();
            prof.calls[kind] += 1;
        }
    }

    void execute(const Step& s, const std::vector<double*>& ptr, double rate, unsigned threads) {
        const auto at = [&](int id) { return id >= 0 ? ptr[id] : nullptr; };
        switch (s.kind) {
            case StepKind::Dense: {
                aik::Epilogue epilogue;
                epilogue.bias = at(s.c);
                epilogue.act = s.act;
                aik::gemm(s.m, s.n, s.k, at(s.a), static_cast<std::ptrdiff_t>(s.k), 1,
                          at(s.b), static_cast<std::ptrdiff_t>(s.n), 1, at(s.out),
                          static_cast<std::ptrdiff_t>(s.n), false, threads, epilogue);
                return;
            }
            case StepKind::GemmTB:
                aik::gemm(s.m, s.n, s.k, at(s.a), static_cast<std::ptrdiff_t>(s.k), 1,
                          at(s.b), 1, static_cast<std::ptrdiff_t>(s.k), at(s.out),
                          static_cast<std::ptrdiff_t>(s.n), false, threads);
                return;
            case StepKind::GemmTA: {
                aik::Epilogue epilogue;
                if (s.param >= 0) {
                    epilogue.sgd_param = at(s.param);
                    epilogue.sgd_rate = rate;
                }
                aik::gemm(s.m, s.n, s.k, at(s.a), 1, static_cast<std::ptrdiff_t>(s.m),
                          at(s.b), static_cast<std::ptrdiff_t>(s.n), 1, at(s.out),
                          static_cast<std::ptrdiff_t>(s.n), false, threads, epilogue);
                return;
            }
            case StepKind::Add: {
                const double* a = at(s.a);
                const double* b = at(s.b);
                double* out = at(s.out);
                const std::size_t n = s.m * s.n;
                const std::size_t chunks = (n + kChunkElements - 1) / kChunkElements;
                for_blocks(chunks, n, threads, [&](std::size_t chunk) {
                    const std::size_t i1 = std::min(n, (chunk + 1) * kChunkElements);
                    for (std::size_t i = chunk * kChunkElements; i < i1; ++i) out[i] = a[i] + b[i];
                });
                return;
            }
            case StepKind::ColSum: {
                const double* a = at(s.a);
                double* sums = at(s.out2);
                double* scratch = at(s.out3);
                const std::size_t blocks = (s.m + kBlockRows - 1) / kBlockRows;
                double* partial = scratch ? scratch : sums;
                for_blocks(blocks, s.m * s.n, threads, [&](std::size_t blk) {
                    double* p = partial + blk * s.n;
                    std::fill(p, p + s.n, 0.0);
                    const std::size_t r1 = std::min(s.m, (blk + 1) * kBlockRows);
                    for (std::size_t r = blk * kBlockRows; r < r1; ++r) {
                        const double* row = a + r * s.n;
                        for (std::size_t j = 0; j < s.n; ++j) p[j] += row[j];
                    }
                });
                combine_blocks(partial, blocks, s.n, sums);
                if (s.param >= 0) {
                    double* param = at(s.param);
                    for (std::size_t j = 0; j < s.n; ++j) param[j] -= rate * sums[j];
                }
                return;
            }
            case StepKind::Delta: {
                Step scaled_step;
                const Step* chosen = &s;
                if (scale_active_ != 1.0 && s.source != DeltaSource::Upstream) {
                    scaled_step = s;
                    scaled_step.scale *= scale_active_;
                    chosen = &scaled_step;
                }
                const Step& s = *chosen;
                double* sums = at(s.out2);
                double* scratch = at(s.out3);
                double* out = at(s.out);
                const double* a = at(s.a);
                const double* b = at(s.b);
                const double* y = at(s.c);
                const std::size_t blocks = (s.m + kBlockRows - 1) / kBlockRows;
                double* partial = sums ? (scratch ? scratch : sums) : nullptr;
                for_blocks(blocks, s.m * s.n, threads, [&](std::size_t blk) {
                    double* p = nullptr;
                    if (partial) {
                        p = partial + blk * s.n;
                        std::fill(p, p + s.n, 0.0);
                    }
                    const std::size_t r0 = blk * kBlockRows;
                    const std::size_t r1 = std::min(s.m, r0 + kBlockRows);
                    switch (s.source) {
                        case DeltaSource::Upstream: delta_dispatch<DeltaSource::Upstream>(s, r0, r1, out, a, b, y, p); break;
                        case DeltaSource::Mse: delta_dispatch<DeltaSource::Mse>(s, r0, r1, out, a, b, y, p); break;
                        case DeltaSource::Ce: delta_dispatch<DeltaSource::Ce>(s, r0, r1, out, a, b, y, p); break;
                    }
                });
                if (sums) {
                    combine_blocks(partial, blocks, s.n, sums);
                    if (s.param >= 0) {
                        double* param = at(s.param);
                        for (std::size_t j = 0; j < s.n; ++j) param[j] -= rate * sums[j];
                    }
                }
                return;
            }
            case StepKind::MseLoss: {
                const double* a = at(s.a);
                const double* b = at(s.b);
                const std::size_t count = s.m * s.n;
                double sum = 0.0;
                for (std::size_t i = 0; i < count; ++i) {
                    const double e = a[i] - b[i];
                    sum += 0.5 * e * e;
                }
                loss_value_ = sum * s.scale;
                return;
            }
            case StepKind::CeLoss: {
                const double* a = at(s.a);
                const double* b = at(s.b);
                double* out = at(s.out);
                const std::size_t classes = s.n;
                double total = 0.0;
                for (std::size_t r = 0; r < s.m; ++r) {
                    const double* l = a + r * classes;
                    double* p = out + r * classes;
                    double top = l[0];
                    for (std::size_t j = 1; j < classes; ++j) top = std::max(top, l[j]);
                    double sum = 0.0;
                    for (std::size_t j = 0; j < classes; ++j) {
                        p[j] = std::exp(l[j] - top);
                        sum += p[j];
                    }
                    const std::size_t label = static_cast<std::size_t>(b[r]);
                    total -= (l[label] - top) - std::log(sum);
                    for (std::size_t j = 0; j < classes; ++j) p[j] /= sum;
                }
                loss_value_ = total * s.scale;
                return;
            }
            case StepKind::TokCeLoss: {
                const double* a = at(s.a);
                const double* b = at(s.b);
                double* out = at(s.out);
                const std::size_t vocab = s.k;
                const std::size_t tokens = s.n / vocab;
                row_loss_.assign(s.m, 0.0);
                row_valid_.assign(s.m, 0);
                for_blocks(s.m, s.m * s.n, threads, [&](std::size_t r) {
                    double total = 0.0;
                    std::size_t valid = 0;
                    for (std::size_t t = 0; t < tokens; ++t) {
                        const double* l = a + (r * tokens + t) * vocab;
                        double* p = out + (r * tokens + t) * vocab;
                        const double label = b[r * tokens + t];
                        if (label < 0.0) {
                            std::fill(p, p + vocab, 0.0);
                            continue;
                        }
                        double top = l[0];
                        for (std::size_t j = 1; j < vocab; ++j) top = std::max(top, l[j]);
                        double sum = 0.0;
                        for (std::size_t j = 0; j < vocab; ++j) {
                            p[j] = std::exp(l[j] - top);
                            sum += p[j];
                        }
                        total -= (l[static_cast<std::size_t>(label)] - top) - std::log(sum);
                        for (std::size_t j = 0; j < vocab; ++j) p[j] /= sum;
                        ++valid;
                    }
                    row_loss_[r] = total;
                    row_valid_[r] = valid;
                });
                double total = 0.0;
                std::size_t valid = 0;
                for (std::size_t r = 0; r < s.m; ++r) {
                    total += row_loss_[r];
                    valid += row_valid_[r];
                }
                token_count_ = valid;
                if (s.scale != 0.0) loss_value_ = valid ? total / static_cast<double>(valid) : 0.0;
                else loss_value_ = total;
                return;
            }
            case StepKind::TokCeGrad: {
                const double* p = at(s.a);
                const double* b = at(s.b);
                double* out = at(s.out);
                const std::size_t vocab = s.k;
                const std::size_t tokens = s.n / vocab;
                double scale = 1.0;
                if (s.scale != 0.0) scale = token_count_ ? 1.0 / static_cast<double>(token_count_) : 0.0;
                scale *= scale_active_;
                for_blocks(s.m, s.m * s.n, threads, [&](std::size_t r) {
                    for (std::size_t t = 0; t < tokens; ++t) {
                        const double label = b[r * tokens + t];
                        const double* pr = p + (r * tokens + t) * vocab;
                        double* o = out + (r * tokens + t) * vocab;
                        if (label < 0.0) {
                            std::fill(o, o + vocab, 0.0);
                            continue;
                        }
                        const std::size_t hit = static_cast<std::size_t>(label);
                        for (std::size_t j = 0; j < vocab; ++j) o[j] = (pr[j] - (j == hit ? 1.0 : 0.0)) * scale;
                    }
                });
                return;
            }
            case StepKind::LayerFwd: {
                thread_local std::vector<const double*> params;
                params.resize(s.list_in.size());
                for (std::size_t i = 0; i < s.list_in.size(); ++i) params[i] = at(s.list_in[i]);
                LayerContext context;
                context.training = train_mode_;
                context.stream = stream_;
                context.threads = threads;
                Layer& layer = *layers_[static_cast<std::size_t>(s.layer)];
                if (s.ctx >= 0) layer.forward_context(at(s.a), at(s.ctx), at(s.out), params.data(), context);
                else layer.forward(at(s.a), at(s.out), params.data(), context);
                return;
            }
            case StepKind::LayerBack: {
                thread_local std::vector<const double*> params;
                thread_local std::vector<double*> grads;
                params.resize(s.list_in.size());
                grads.resize(s.list_out.size());
                for (std::size_t i = 0; i < s.list_in.size(); ++i) params[i] = at(s.list_in[i]);
                for (std::size_t i = 0; i < s.list_out.size(); ++i) grads[i] = at(s.list_out[i]);
                LayerContext context;
                context.training = true;
                context.stream = stream_;
                context.threads = threads;
                Layer& layer = *layers_[static_cast<std::size_t>(s.layer)];
                if (s.ctx >= 0) {
                    layer.backward_context(at(s.b), at(s.ctx), at(s.c), at(s.a), at(s.out), at(s.out2), params.data(),
                                           grads.data(), context);
                } else {
                    layer.backward(at(s.b), at(s.c), at(s.a), at(s.out), params.data(), grads.data(), context);
                }
                return;
            }
            case StepKind::Sgd: {
                double* param = at(s.a);
                const double* grad = at(s.b);
                const std::size_t n = s.m * s.n;
                const std::size_t chunks = (n + kChunkElements - 1) / kChunkElements;
                for_blocks(chunks, n, threads, [&](std::size_t chunk) {
                    const std::size_t i1 = std::min(n, (chunk + 1) * kChunkElements);
                    for (std::size_t i = chunk * kChunkElements; i < i1; ++i) param[i] -= rate * grad[i];
                });
                return;
            }
        }
    }

    Built built_;
    LossKind loss_kind_;
    std::vector<double*> params_;
    bool resolved_ = false;
    Plan step_plan_;
    Plan grad_plan_;
    std::vector<double*> step_pointers_;
    std::vector<double*> grad_pointers_;
    double* arena_ = nullptr;
    std::size_t arena_doubles_ = 0;
    std::size_t separate_doubles_ = 0;
    std::size_t batch_ = 0;
    double loss_value_ = 0.0;
    std::size_t token_count_ = 0;
    std::vector<double> row_loss_;
    std::vector<std::size_t> row_valid_;
    std::vector<std::unique_ptr<Layer>> layers_;
    bool train_mode_ = false;
    bool has_state_ = false;
    std::uint64_t stream_ = 0;
    Precision precision_ = Precision::F64;
    PrecisionInfo info_;
    bool scaling_ = false;
    bool last_finite_ = true;
    double scale_active_ = 1.0;
    std::size_t growth_interval_ = 2000;
    std::vector<std::vector<double>> working_;
    std::vector<double*> work_params_;
    std::vector<double*> mixed_step_pointers_;
    std::vector<double*> mixed_grad_pointers_;
    std::vector<double> input_copy_;
};

}

std::unique_ptr<Compiled> compile(const ModelSpec& spec, LossKind loss, Reduction reduction,
                                  const std::vector<double*>& params, bool lean) {
    if (spec.layers.empty()) throw std::runtime_error("ai::compile expects a model with at least one layer");
    if (params.size() != spec.param_count()) {
        throw std::runtime_error("ai::compile internal error: parameter count mismatch");
    }
    Built built = build_forward(spec, loss, reduction);
    std::vector<int> param_grads = differentiate(built);
    return std::unique_ptr<Compiled>(new Program(std::move(built), std::move(param_grads), loss, params, lean));
}

}
}
