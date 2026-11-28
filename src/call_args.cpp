#include "call_args.hpp"
#include "ast.hpp"

#include <cctype>
#include <unordered_map>

namespace csy {

namespace {

bool is_keyword(const ExprPtr& e) {
    return e && e->kind == ExprKind::Call && e->kids().callee && e->kids().callee->kind == ExprKind::Ident &&
           e->kids().callee->name == "__kw" && e->kids().args.size() == 2;
}

ExprPtr clone_constant(const ExprPtr& e) {
    auto out = make_expr(e->kind, e->tok);
    out->depth = e->depth;
    out->int_val = e->int_val;
    out->float_val = e->float_val;
    out->str_val = e->str_val;
    out->bool_val = e->bool_val;
    out->name = e->name;
    out->op = e->op;
    switch (e->kind) {
        case ExprKind::Unary:
            out->kids_mut().operand = clone_constant(e->kids().operand);
            break;
        case ExprKind::VectorLiteral:
            for (const auto& x : e->kids().elements) out->kids_mut().elements.push_back(clone_constant(x));
            break;
        case ExprKind::DictLiteral:
            for (const auto& kv : e->kids().dict_pairs)
                out->kids_mut().dict_pairs.emplace_back(clone_constant(kv.first), clone_constant(kv.second));
            break;
        default:
            break;
    }
    return out;
}

std::string shown_name(const std::string& internal) {
    const std::string prefix = "__csy_u";
    if (internal.compare(0, prefix.size(), prefix) != 0) return internal;
    size_t i = prefix.size();
    while (i < internal.size() && std::isdigit(static_cast<unsigned char>(internal[i]))) ++i;
    if (i < internal.size() && internal[i] == '_') return internal.substr(i + 1);
    return internal;
}

class Expander {
public:
    std::unordered_map<std::string, const Stmt*> table;
    std::string error;

    void fail(const NodeTok& tok, const std::string& message) {
        if (error.empty()) error = tok.loc() + ": " + message;
    }

    void expr(ExprPtr& e) {
        if (!e || !error.empty()) return;
        switch (e->kind) {
            case ExprKind::Binary:
                expr(e->kids_mut().left);
                expr(e->kids_mut().right);
                break;
            case ExprKind::Unary:
                expr(e->kids_mut().operand);
                break;
            case ExprKind::Assign:
            case ExprKind::CompoundAssign:
                expr(e->kids_mut().target);
                expr(e->kids_mut().value);
                break;
            case ExprKind::Member:
                expr(e->kids_mut().object);
                break;
            case ExprKind::Index:
                expr(e->kids_mut().object);
                expr(e->kids_mut().index);
                break;
            case ExprKind::VectorLiteral:
                for (auto& x : e->kids_mut().elements) expr(x);
                break;
            case ExprKind::DictLiteral:
                for (auto& kv : e->kids_mut().dict_pairs) {
                    expr(kv.first);
                    expr(kv.second);
                }
                break;
            case ExprKind::Call:
                expr(e->kids_mut().callee);
                for (auto& a : e->kids_mut().args) expr(a);
                if (error.empty()) rewrite_call(e);
                break;
            default:
                break;
        }
    }

    void rewrite_call(ExprPtr& e) {
        auto& args = e->kids_mut().args;
        bool any_keyword = false;
        for (const auto& a : args) any_keyword = any_keyword || is_keyword(a);
        const ExprPtr& callee = e->kids().callee;
        const Stmt* decl = nullptr;
        if (callee && callee->kind == ExprKind::Ident) {
            auto it = table.find(callee->name);
            if (it != table.end()) decl = it->second;
        }
        if (!decl) {
            if (any_keyword)
                fail(e->tok, "keyword arguments (name=value) only work when calling a function declared with func by its name");
            return;
        }
        const StmtAux& aux = decl->aux();
        if (!any_keyword && aux.param_defaults.empty() && !aux.has_rest) return;

        const std::string shown = shown_name(callee->name);
        const size_t total = aux.params.size();
        const size_t fixed = aux.has_rest ? total - 1 : total;

        std::vector<ExprPtr> positional;
        std::vector<std::pair<std::string, ExprPtr>> keywords;
        for (const auto& a : args) {
            if (is_keyword(a)) keywords.emplace_back(a->kids().args[0]->str_val, a->kids().args[1]);
            else positional.push_back(a);
        }
        std::vector<ExprPtr> extras;
        if (positional.size() > fixed) {
            if (!aux.has_rest) {
                fail(e->tok, "'" + shown + "' takes at most " + std::to_string(fixed) +
                             (fixed == 1 ? " argument" : " arguments") + ", but this call passes " + std::to_string(positional.size()));
                return;
            }
            extras.assign(positional.begin() + static_cast<std::ptrdiff_t>(fixed), positional.end());
            positional.resize(fixed);
        }
        std::vector<ExprPtr> filled(fixed);
        for (size_t i = 0; i < positional.size(); ++i) filled[i] = positional[i];
        for (auto& kw : keywords) {
            size_t index = fixed;
            for (size_t i = 0; i < fixed; ++i) if (aux.params[i] == kw.first) { index = i; break; }
            if (index == fixed) {
                fail(e->tok, "'" + shown + "' has no parameter named '" + kw.first + "'");
                return;
            }
            if (filled[index]) {
                fail(e->tok, "'" + shown + "' got more than one value for '" + kw.first + "'");
                return;
            }
            filled[index] = kw.second;
        }
        for (size_t i = 0; i < fixed; ++i) {
            if (filled[i]) continue;
            if (i < aux.param_defaults.size() && aux.param_defaults[i]) {
                filled[i] = clone_constant(aux.param_defaults[i]);
                continue;
            }
            fail(e->tok, "'" + shown + "' needs a value for '" + aux.params[i] + "', but this call does not give one");
            return;
        }
        if (aux.has_rest) {
            auto rest = make_expr(ExprKind::VectorLiteral, e->tok);
            rest->kids_mut().elements = std::move(extras);
            filled.push_back(rest);
        }
        args = std::move(filled);
    }

    void body(std::vector<StmtPtr>& statements, bool top) {
        for (auto& s : statements) {
            if (!s || !error.empty()) continue;
            switch (s->kind) {
                case StmtKind::FuncDecl:
                    if (!top && (!s->aux().param_defaults.empty() || s->aux().has_rest))
                        fail(s->tok, "default values and '*' parameters work on top-level functions only");
                    body(s->body, false);
                    break;
                case StmtKind::VarDecl:
                case StmtKind::ExprStmt:
                    expr(s->expr);
                    break;
                case StmtKind::If:
                    expr(s->cond);
                    body(s->aux_mut().then_body, false);
                    for (auto& branch : s->aux_mut().elifs) {
                        expr(branch.first);
                        body(branch.second, false);
                    }
                    body(s->aux_mut().else_body, false);
                    break;
                case StmtKind::While:
                    expr(s->cond);
                    body(s->body, false);
                    break;
                case StmtKind::For:
                    expr(s->aux_mut().iterable);
                    body(s->body, false);
                    break;
                case StmtKind::Try:
                    body(s->body, false);
                    body(s->aux_mut().then_body, false);
                    break;
                case StmtKind::Block:
                    body(s->body, false);
                    break;
                case StmtKind::Return:
                    expr(s->ret_value);
                    break;
                default:
                    break;
            }
        }
    }
};

}

bool expand_call_arguments(std::vector<SourceUnit>& units, std::string& error) {
    Expander ex;
    for (const auto& unit : units)
        for (const auto& s : unit.parsed.module.body)
            if (s && s->kind == StmtKind::FuncDecl) ex.table[s->aux().func_name] = s.get();
    for (auto& unit : units) {
        ex.body(unit.parsed.module.body, true);
        if (!ex.error.empty()) {
            error = ex.error;
            return false;
        }
    }
    return true;
}

}
