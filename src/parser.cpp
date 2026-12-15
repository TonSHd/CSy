#include "parser.hpp"
#include "suggest.hpp"
#include <cctype>
#include <unordered_map>
#include <unordered_set>
#include <stdexcept>
#include <sstream>
#include <cmath>
#include "resource.hpp"

namespace csy {

class Parser {
public:
    Parser(const std::vector<Token>& tokens, const std::string& file,
           const std::string& source)
        : tokens_(tokens), file_(file), source_(source) { scan_aliases(); }

    std::vector<StmtPtr> pending_extra_;
    std::unordered_set<std::string> as_names_;

    ParseResult run() {
        ParseResult r;
        r.module.file = file_;
        try {
            while (!at_end()) {
                if (check(TokenType::END_OF_FILE)) break;
                auto s = parse_stmt();
                for (auto& h : hoisted_) r.module.body.push_back(h);
                hoisted_.clear();
                if (s) r.module.body.push_back(s);
                for (auto& extra : pending_extra_) r.module.body.push_back(extra);
                pending_extra_.clear();
            }
            r.module.explains = std::move(explains_);
            if (!directive_aliases_.empty()) check_alias_collisions(r.module);
            check_class_cycles();
            r.ok = !diags_.has_errors();
        } catch (const std::runtime_error& e) {
            diags_.error(file_, cur_line(), cur_col(), e.what());
            r.ok = false;
        }
        r.diags = std::move(diags_);
        return r;
    }

private:
    struct DepthScope {
        size_t& depth;
        explicit DepthScope(size_t& current, const char* what) : depth(current) {
            if (depth >= 256) throw std::runtime_error(std::string("maximum ") + what + " nesting depth exceeded (256)");
            ++depth;
        }
        ~DepthScope() { --depth; }
    };

    const std::vector<Token>& tokens_;
    const std::string& file_;
    const std::string& source_;
    size_t pos_ = 0;
    size_t stmt_counter_ = 0;
    size_t synth_counter_ = 0;
    std::vector<StmtPtr> hoisted_;
    size_t statement_depth_ = 0;

    struct AliasInfo { TokenType type; size_t decl_pos; int line; int col; std::string directive; };
    struct ClassBase { std::string base; Token where; };
    std::unordered_map<std::string, ClassBase> class_bases_;
    std::unordered_map<std::string, AliasInfo> directive_aliases_;
    std::unordered_set<std::string> out_aliases_;
    std::unordered_map<std::string, ExprPtr> using_targets_;
    std::unordered_map<std::string, int> using_lines_;
    std::vector<StmtPtr> explains_;
    static constexpr size_t kMaxExplainText = 4096;
    static constexpr size_t kMaxExplainRefs = 256;

    void scan_aliases() {
        for (size_t i = 0; i + 1 < tokens_.size(); ++i)
            if (tokens_[i].type == TokenType::KW_AS && tokens_[i + 1].type == TokenType::IDENT) as_names_.insert(tokens_[i + 1].text);
        for (size_t i = 0; i + 3 < tokens_.size(); ++i) {
            if (tokens_[i].type != TokenType::KW_USING) continue;
            const TokenType d = tokens_[i + 1].type;
            if (d != TokenType::KW_INC && d != TokenType::KW_CONNECT && d != TokenType::KW_EXPLAIN) continue;
            if (tokens_[i + 2].type != TokenType::KW_AS || tokens_[i + 3].type != TokenType::IDENT) continue;
            directive_aliases_.emplace(tokens_[i + 3].text,
                                       AliasInfo{d, i, tokens_[i + 3].line, tokens_[i + 3].col, tokens_[i + 1].text});
        }
    }

    void skip_statement() {
        while (!at_end() && !check(TokenType::SEMI) && !check(TokenType::END_OF_FILE)) advance();
        if (check(TokenType::SEMI)) advance();
    }

    void check_class_cycles() {
        for (const auto& entry : class_bases_) {
            std::unordered_set<std::string> seen{entry.first};
            std::string at = entry.second.base;
            while (true) {
                if (at == entry.first) {
                    error(entry.second.where, "class '" + entry.first + "' extends itself through its base classes");
                    break;
                }
                if (!seen.insert(at).second) break;
                auto next = class_bases_.find(at);
                if (next == class_bases_.end()) break;
                at = next->second.base;
            }
        }
    }

    void check_alias_collisions(const Module& module) {
        std::unordered_map<std::string, std::string> used;
        for (const auto& s : module.body) {
            if (!s) continue;
            switch (s->kind) {
                case StmtKind::FuncDecl:
                    if (!s->aux().func_name.empty() && s->aux().func_name[0] != '$') used.emplace(s->aux().func_name, "the function '" + s->aux().func_name + "'");
                    break;
                case StmtKind::VarDecl:
                    if (s->expr && s->expr->kind == ExprKind::Assign && s->expr->kids().target && s->expr->kids().target->kind == ExprKind::Ident)
                        used.emplace(s->expr->kids().target->name, "the variable '" + s->expr->kids().target->name + "'");
                    break;
                case StmtKind::Import: used.emplace(s->aux().import_alias, "the #inc name '" + s->aux().import_alias + "'"); break;
                case StmtKind::Connect: used.emplace(s->aux().connect_alias, "the #connect namespace '" + s->aux().connect_alias + "'"); break;
                case StmtKind::Using: used.emplace(s->aux().using_alias, "the using name '" + s->aux().using_alias + "'"); break;
                default: break;
            }
        }
        for (const auto& kv : directive_aliases_) {
            auto clash = used.find(kv.first);
            if (clash != used.end())
                diags_.error(file_, kv.second.line, kv.second.col,
                             "the alias '" + kv.first + "' for " + kv.second.directive + " is already used as " + clash->second + " in this file");
        }
    }
    size_t expression_depth_ = 0;
    size_t unary_depth_ = 0;
    DiagBag diags_;

    const Token& peek(int ahead = 0) const {
        static Token sentinel;
        size_t p = pos_ + ahead;
        if (p >= tokens_.size()) return sentinel;
        return tokens_[p];
    }
    const Token& current() const { return peek(0); }
    bool at_end() const { return pos_ >= tokens_.size() || current().type == TokenType::END_OF_FILE; }
    bool check(TokenType t) const { return current().type == t; }
    bool check_any(std::initializer_list<TokenType> ts) const {
        for (auto t : ts) if (check(t)) return true;
        return false;
    }
    const Token& advance() {
        const Token& t = peek(0);
        if (!at_end()) pos_++;
        return t;
    }
    const Token& expect(TokenType t, const std::string& what) {
        if (check(t)) return advance();
        if (t == TokenType::SEMI) {
            warn(current(), "missing ';' - the compiler is treating one as inserted here");
            return current();
        }
        error(current(), "expected " + what + " but got '" + current().text + "'");
        return current();
    }
    const Token& expect_close(const Token& opener, const std::string& label) {
        if (check(TokenType::EXT)) return advance();
        error(current(), "expected '::ext' but got '" + current().text + "'");
        diags_.note("the " + label + " block that starts on line " + std::to_string(opener.line) + " is never closed with '::ext'");
        return current();
    }
    int cur_line() const { return current().line; }
    int cur_col() const { return current().col; }

    void error(const Token& tok, const std::string& msg) {
        diags_.error(file_, tok.line, tok.col, msg, tok.text.empty() ? 1 : static_cast<int>(tok.text.size()));
        if (diags_.error_limit_reached()) {
            throw std::runtime_error("too many errors in this file - stopping here");
        }
    }

    ExprPtr seal(ExprPtr e) {
        uint32_t child = 0;
        auto take = [&](const ExprPtr& c) { if (c && c->depth > child) child = c->depth; };
        take(e->kids().left); take(e->kids().right); take(e->kids().operand); take(e->kids().target); take(e->kids().value);
        take(e->kids().callee); take(e->kids().object); take(e->kids().index);
        for (const auto& a : e->kids().args) take(a);
        e->depth = child + 1;
        if (e->depth > kMaxExprTreeDepth) {
            throw std::runtime_error("expression is too long or too deeply chained (limit " +
                                     std::to_string(kMaxExprTreeDepth) +
                                     " levels) - split it into several statements");
        }
        return e;
    }
    void warn(const Token& tok, const std::string& msg) {
        diags_.warn(file_, tok.line, tok.col, msg, tok.text.empty() ? 1 : static_cast<int>(tok.text.size()));
    }

    StmtPtr parse_stmt() {
        DepthScope depth(statement_depth_, "statement");
        if ((++stmt_counter_ & 0x3ff) == 0) res::check("parsing");
        const Token& t = current();
        switch (t.type) {
            case TokenType::KW_INC:   return parse_import();
            case TokenType::KW_CONNECT: return parse_connect();
            case TokenType::KW_EXPLAIN: return parse_explain();
            case TokenType::KW_FUNC:  return parse_func();
            case TokenType::KW_IF:    return parse_if();
            case TokenType::KW_WHILE: return parse_while();
            case TokenType::KW_FOR:   return parse_for();
            case TokenType::KW_RT:    return parse_return();
            case TokenType::KW_USING: return parse_using();
            case TokenType::KW_CLASS: return parse_class();
            case TokenType::KW_TRY:   return parse_try();
            case TokenType::KW_STOP: {
                Token t = advance();
                expect(TokenType::SEMI, "';'");
                return make_stmt(StmtKind::Break, t);
            }
            case TokenType::KW_SKIP: {
                Token t = advance();
                expect(TokenType::SEMI, "';'");
                return make_stmt(StmtKind::Continue, t);
            }
            case TokenType::EXT:
                error(t, "unexpected '::ext' - no matching block to close");
                advance();
                return nullptr;
            default:
                if (t.type == TokenType::IDENT && statement_depth_ == 1) {
                    auto alias = directive_aliases_.find(t.text);
                    if (alias != directive_aliases_.end()) {
                        if (pos_ < alias->second.decl_pos) {
                            error(t, "'" + t.text + "' is used before it is declared as an alias for " + alias->second.directive +
                                     " (the 'using " + alias->second.directive + " as " + t.text + ";' is on line " +
                                     std::to_string(alias->second.line) + ")");
                            skip_statement();
                            return nullptr;
                        }
                        switch (alias->second.type) {
                            case TokenType::KW_INC: return parse_import();
                            case TokenType::KW_CONNECT: return parse_connect();
                            default: return parse_explain();
                        }
                    }
                }
                if (t.type == TokenType::IDENT && t.text == "elif") {
                    error(t, "'elif' isn't CSy - this language uses 'orf' instead");
                    advance();
                    if (!check(TokenType::COLON)) {
                        parse_expr();
                    }
                    if (check(TokenType::COLON)) advance();
                    parse_block_body();
                    return nullptr;
                }
                if (t.type == TokenType::IDENT && t.text == "inc") {
                    warn(t, "missing '#' before 'inc' - treating this as '#inc'");
                    return parse_import();
                }
                if (t.type == TokenType::IDENT && t.text == "match" && looks_like_match()) return parse_match();
                return parse_expr_or_vardecl();
        }
    }

    StmtPtr parse_import() {
        Token inc = advance();
        if (!check(TokenType::IDENT)) {
            error(current(), "expected module name after '#inc'");
            return nullptr;
        }
        Token mod = advance();
        std::string module_name = mod.text;
        std::string alias = module_name;
        if (check(TokenType::KW_AS)) {
            advance();
            if (!check(TokenType::IDENT)) {
                error(current(), "expected alias name after 'as'");
                return nullptr;
            }
            Token al = advance();
            alias = al.text;
        }
        expect(TokenType::SEMI, "';'");
        auto s = make_stmt(StmtKind::Import, inc);
        s->aux_mut().import_module = module_name;
        s->aux_mut().import_alias = alias;
        return s;
    }

    static std::string default_namespace(const std::string& path) {
        const size_t slash = path.find_last_of("/\\");
        std::string name = slash == std::string::npos ? path : path.substr(slash + 1);
        const size_t dot = name.find_last_of('.');
        if (dot != std::string::npos) name.erase(dot);
        if (name.empty() || std::isdigit(static_cast<unsigned char>(name[0])) || is_keyword(name)) return std::string();
        for (unsigned char c : name) if (!(std::isalnum(c) || c == '_')) return std::string();
        return name;
    }

    StmtPtr parse_connect() {
        Token directive = advance();
        if (!check(TokenType::STRING)) {
            error(current(), "expected a quoted .csy path after '#connect'");
            return nullptr;
        }
        Token path = advance();
        std::string alias = default_namespace(path.text);
        if (check(TokenType::KW_AS)) {
            advance();
            if (!check(TokenType::IDENT)) {
                error(current(), "expected a namespace name after 'as'");
                return nullptr;
            }
            alias = advance().text;
        } else if (alias.empty()) {
            error(path, "the file name in '" + path.text + "' cannot be used as a namespace name; write 'as name' after the path");
            return nullptr;
        }
        auto stmt = make_stmt(StmtKind::Connect, directive);
        stmt->aux_mut().connect_path = path.text;
        stmt->aux_mut().connect_alias = alias;
        if (!check(TokenType::LBRACE)) {
            stmt->aux_mut().connect_all = true;
            expect(TokenType::SEMI, "';'");
            return stmt;
        }
        advance();
        while (!at_end() && !check(TokenType::RBRACE)) {
            if (!check(TokenType::IDENT)) {
                error(current(), "expected a function or variable name in the '#connect' allowlist");
                advance();
                continue;
            }
            stmt->aux_mut().connect_exports.push_back(advance().text);
            if (check(TokenType::SEMI) || check(TokenType::COMMA)) advance();
            else if (!check(TokenType::RBRACE)) {
                error(current(), "expected ';' or ',' between connected names");
                break;
            }
        }
        if (check(TokenType::RBRACE)) advance();
        else error(current(), "expected '}' to close the '#connect' allowlist");
        if (check(TokenType::SEMI)) advance();
        return stmt;
    }

    StmtPtr parse_directive_alias(const Token& using_tok, size_t using_pos) {
        Token directive = advance();
        if (statement_depth_ != 1) {
            error(using_tok, "a directive alias can only be declared at the top level of a file");
            skip_statement();
            return nullptr;
        }
        if (!check(TokenType::KW_AS)) {
            error(current(), "expected 'as' and the new name after '" + directive.text + "'");
            skip_statement();
            return nullptr;
        }
        advance();
        if (!check(TokenType::IDENT)) {
            error(current(), "expected the new name for '" + directive.text + "' after 'as'");
            skip_statement();
            return nullptr;
        }
        Token alias = advance();
        expect(TokenType::SEMI, "';'");
        auto known = directive_aliases_.find(alias.text);
        if (known != directive_aliases_.end() && known->second.decl_pos != using_pos) {
            error(alias, "'" + alias.text + "' is already an alias for " + known->second.directive + " (declared on line " +
                         std::to_string(known->second.line) + ")");
            return nullptr;
        }
        auto s = make_stmt(StmtKind::DirectiveAlias, using_tok);
        s->aux_mut().alias_directive = directive.text;
        s->aux_mut().using_alias = alias.text;
        return s;
    }

    bool read_qualified_name(std::string& out) {
        if (!check(TokenType::IDENT)) return false;
        out = advance().text;
        if (check(TokenType::DCOLON) && pos_ + 1 < tokens_.size() && tokens_[pos_ + 1].type == TokenType::IDENT) {
            advance();
            out += "::" + advance().text;
        }
        return true;
    }

    StmtPtr parse_explain() {
        Token directive = advance();
        auto fail = [&](const std::string& msg) -> StmtPtr { error(current(), msg); skip_statement(); return nullptr; };
        std::string name;
        if (!read_qualified_name(name))
            return fail("expected the function or variable name to explain after '#explain' (to write a plain comment that starts "
                        "with the word explain, put a space after the '#')");
        if (!check(TokenType::GT)) return fail("expected '>' and the explanation in quotes after '#explain " + name + "'");
        advance();
        if (!check(TokenType::STRING)) return fail("expected the explanation in quotes after '>'");
        Token text = advance();
        if (text.text.size() > kMaxExplainText)
            return fail("the explanation is longer than " + std::to_string(kMaxExplainText) + " characters");
        std::vector<std::string> refs;
        if (check(TokenType::IDENT) && current().text == "ref") {
            advance();
            if (!check(TokenType::LPAREN)) return fail("expected '(' after 'ref'");
            advance();
            while (!check(TokenType::RPAREN)) {
                std::string ref;
                if (!read_qualified_name(ref)) return fail("expected a function or variable name inside ref(...)");
                if (refs.size() >= kMaxExplainRefs) return fail("ref(...) lists more than " + std::to_string(kMaxExplainRefs) + " names");
                refs.push_back(ref);
                if (check(TokenType::COMMA)) advance();
                else if (!check(TokenType::RPAREN)) return fail("expected ',' or ')' in ref(...)");
            }
            advance();
        }
        expect(TokenType::SEMI, "';'");
        auto s = make_stmt(StmtKind::Explain, directive);
        s->aux_mut().explain_name = name;
        s->aux_mut().explain_text = text.text;
        s->aux_mut().explain_refs = std::move(refs);
        explains_.push_back(s);
        return nullptr;
    }

    StmtPtr parse_using() {
        const size_t using_pos = pos_;
        Token u = advance();
        if (check(TokenType::KW_INC) || check(TokenType::KW_CONNECT) || check(TokenType::KW_EXPLAIN))
            return parse_directive_alias(u, using_pos);
        ExprPtr e = parse_expr();
        if (!check(TokenType::KW_AS)) {
            error(current(), "expected 'as' after using-expression");
            return nullptr;
        }
        advance();
        if (!check(TokenType::IDENT)) {
            error(current(), "expected alias name after 'as'");
            return nullptr;
        }
        Token al = advance();
        expect(TokenType::SEMI, "';'");
        if (e && e->kind == ExprKind::Ident) {
            auto known = using_targets_.find(e->name);
            if (known != using_targets_.end()) e = clone_repeatable(known->second);
        }
        auto earlier = using_lines_.find(al.text);
        if (earlier != using_lines_.end()) {
            error(al, "the using name '" + al.text + "' is already declared on line " + std::to_string(earlier->second));
            return nullptr;
        }
        using_lines_[al.text] = al.line;
        if (e) using_targets_[al.text] = e;
        if (e && e->kind == ExprKind::Member && e->name == "out") out_aliases_.insert(al.text);
        auto s = make_stmt(StmtKind::Using, u);
        s->aux_mut().using_expr = e;
        s->aux_mut().using_alias = al.text;
        return s;
    }

    StmtPtr parse_func() {
        Token f = advance();
        if (!check(TokenType::IDENT)) {
            error(current(), "expected function name after 'func'");
            return nullptr;
        }
        Token name = advance();
        expect(TokenType::LPAREN, "'('");
        std::vector<std::string> params;
        std::vector<ExprPtr> defaults;
        bool has_default = false;
        bool has_rest = false;
        while (!check(TokenType::RPAREN)) {
            if (has_rest) {
                error(current(), "the '*" + params.back() + "' parameter has to be the last one");
                return nullptr;
            }
            const bool is_rest = check(TokenType::STAR);
            if (is_rest) advance();
            if (!check(TokenType::IDENT)) {
                error(current(), is_rest ? "expected a name after '*' in the parameter list" : "expected parameter name");
                return nullptr;
            }
            Token p = advance();
            params.push_back(p.text);
            ExprPtr default_value;
            if (is_rest) {
                has_rest = true;
            } else if (check(TokenType::ASSIGN)) {
                advance();
                Token value_tok = current();
                default_value = parse_expr();
                if (!is_constant_default(default_value)) {
                    error(value_tok, "a default value has to be a plain literal: a number, a string, true, false, none, or a vector or dict of those");
                    return nullptr;
                }
                has_default = true;
            } else if (has_default) {
                error(p, "'" + p.text + "' has no default value but follows a parameter that has one; put the parameters with defaults last");
                return nullptr;
            }
            defaults.push_back(default_value);
            if (check(TokenType::COMMA)) {
                advance();
                if (check(TokenType::RPAREN)) break;
            } else {
                break;
            }
        }
        expect(TokenType::RPAREN, "')'");
        expect(TokenType::COLON, "':'");
        std::vector<StmtPtr> body = parse_block_body();
        expect_close(f, "'func " + name.text + "'");
        auto s = make_stmt(StmtKind::FuncDecl, f);
        s->aux_mut().func_name = name.text;
        s->aux_mut().params = std::move(params);
        if (has_default) s->aux_mut().param_defaults = std::move(defaults);
        s->aux_mut().has_rest = has_rest;
        s->body = std::move(body);
        return s;
    }

    static bool is_constant_default(const ExprPtr& e) {
        if (!e) return false;
        switch (e->kind) {
            case ExprKind::Int: case ExprKind::Float: case ExprKind::String: case ExprKind::Bool: case ExprKind::None:
                return true;
            case ExprKind::Unary:
                return e->op == TokenType::MINUS && e->kids().operand &&
                       (e->kids().operand->kind == ExprKind::Int || e->kids().operand->kind == ExprKind::Float);
            case ExprKind::VectorLiteral:
                for (const auto& x : e->kids().elements) if (!is_constant_default(x)) return false;
                return true;
            case ExprKind::DictLiteral:
                for (const auto& kv : e->kids().dict_pairs)
                    if (!is_constant_default(kv.first) || !is_constant_default(kv.second)) return false;
                return true;
            default:
                return false;
        }
    }

    StmtPtr parse_class() {
        Token c = advance();
        if (!check(TokenType::IDENT)) {
            error(current(), "expected class name after 'class'");
            return nullptr;
        }
        Token name = advance();
        std::string class_name = name.text;

        expect(TokenType::LPAREN, "'('");
        std::vector<std::string> fields;
        while (!check(TokenType::RPAREN)) {
            if (!check(TokenType::IDENT)) {
                error(current(), "expected a field name");
                return nullptr;
            }
            Token fld = advance();
            for (const auto& existing : fields) {
                if (existing == fld.text) {
                    error(fld, "the field '" + fld.text + "' is declared twice in class " + class_name);
                    break;
                }
            }
            fields.push_back(fld.text);
            if (check(TokenType::COMMA)) {
                advance();
                if (check(TokenType::RPAREN)) break;
            } else {
                break;
            }
        }
        expect(TokenType::RPAREN, "')'");

        bool has_base = false;
        std::string base_name;
        std::vector<ExprPtr> base_args;
        if (check(TokenType::KW_EXTENDS)) {
            advance();
            if (!check(TokenType::IDENT)) {
                error(current(), "expected base class name after 'extends'");
                return nullptr;
            }
            has_base = true;
            const Token base_tok = advance();
            base_name = base_tok.text;
            if (base_name == class_name) {
                error(base_tok, "class '" + class_name + "' cannot extend itself");
            } else {
                class_bases_[class_name] = ClassBase{base_name, base_tok};
            }
            expect(TokenType::LPAREN, "'(' after base class name");
            while (!check(TokenType::RPAREN)) {
                base_args.push_back(parse_expr());
                if (check(TokenType::COMMA)) {
                    advance();
                    if (check(TokenType::RPAREN)) break;
                } else {
                    break;
                }
            }
            expect(TokenType::RPAREN, "')'");
        }
        expect(TokenType::COLON, "':'");

        std::vector<std::pair<std::string, std::string>> methods;
        while (!check(TokenType::EXT) && !at_end()) {
            if (!check(TokenType::KW_FUNC)) {
                error(current(), "expected a method ('func ...') inside class '" + class_name + "'");
                advance();
                continue;
            }
            StmtPtr method = parse_func();
            if (!method) continue;
            if (!method->aux().param_defaults.empty() || method->aux().has_rest)
                error(method->tok, "default values and '*' parameters are not supported on class methods");
            std::string bare_name = method->aux().func_name;
            std::string mangled = "$" + class_name + "$" + bare_name;
            method->aux_mut().func_name = mangled;
            methods.push_back({bare_name, mangled});
            pending_extra_.push_back(method);
        }
        expect_close(c, "'class " + class_name + "'");

        auto ctor = make_stmt(StmtKind::FuncDecl, c);
        ctor->aux_mut().func_name = class_name;
        ctor->aux_mut().params = fields;

        auto dict_lit = make_expr(ExprKind::DictLiteral, c);
        for (const auto& f : fields) {
            auto key = make_expr(ExprKind::String, c);
            key->str_val = f;
            auto val = make_expr(ExprKind::Ident, c);
            val->name = f;
            dict_lit->kids_mut().dict_pairs.push_back({key, val});
        }
        for (const auto& m : methods) {
            auto key = make_expr(ExprKind::String, c);
            key->str_val = m.first;
            auto val = make_expr(ExprKind::Ident, c);
            val->name = m.second;
            dict_lit->kids_mut().dict_pairs.push_back({key, val});
        }

        ExprPtr ret_value = dict_lit;
        if (has_base) {
            std::string base_tmp = "$base$" + class_name;
            auto base_call = make_expr(ExprKind::Call, c);
            auto base_callee = make_expr(ExprKind::Ident, c);
            base_callee->name = base_name;
            base_call->kids_mut().callee = base_callee;
            base_call->kids_mut().args = base_args;

            auto base_assign = make_expr(ExprKind::Assign, c);
            auto base_target = make_expr(ExprKind::Ident, c);
            base_target->name = base_tmp;
            base_assign->kids_mut().target = base_target;
            base_assign->kids_mut().value = base_call;
            auto base_stmt = make_stmt(StmtKind::VarDecl, c);
            base_stmt->expr = base_assign;
            ctor->body.push_back(base_stmt);

            auto merge_call = make_expr(ExprKind::Call, c);
            auto merge_callee = make_expr(ExprKind::Ident, c);
            merge_callee->name = "dict_merge";
            merge_call->kids_mut().callee = merge_callee;
            auto base_ref = make_expr(ExprKind::Ident, c);
            base_ref->name = base_tmp;
            merge_call->kids_mut().args = {base_ref, dict_lit};
            ret_value = merge_call;
        }

        auto ret = make_stmt(StmtKind::Return, c);
        ret->ret_value = ret_value;
        ctor->body.push_back(ret);

        return ctor;
    }

    StmtPtr parse_try() {
        Token t = advance();
        expect(TokenType::COLON, "':'");
        std::vector<StmtPtr> try_body = parse_block_body();
        if (!check(TokenType::KW_CATCH)) {
            error(current(), "expected 'catch' after 'try' block");
            if (check(TokenType::EXT)) advance();
            return nullptr;
        }
        advance();
        if (!check(TokenType::IDENT)) {
            error(current(), "expected a name to bind the error to after 'catch'");
            return nullptr;
        }
        std::string catch_var = advance().text;
        expect(TokenType::COLON, "':'");
        std::vector<StmtPtr> catch_body = parse_block_body();
        expect_close(t, "'try'");
        auto s = make_stmt(StmtKind::Try, t);
        s->body = std::move(try_body);
        s->aux_mut().catch_var = catch_var;
        s->aux_mut().then_body = std::move(catch_body);
        return s;
    }

    StmtPtr parse_if() {
        Token i = advance();
        ExprPtr cond = parse_expr();
        expect(TokenType::COLON, "':'");
        std::vector<StmtPtr> then_body = parse_block_body();
        std::vector<std::pair<ExprPtr, std::vector<StmtPtr>>> elifs;
        std::vector<StmtPtr> else_body;
        while (check(TokenType::KW_ELIF) || check(TokenType::KW_ELSE)) {
            if (check(TokenType::KW_ELIF)) {
                advance();
                ExprPtr econd = parse_expr();
                expect(TokenType::COLON, "':'");
                auto ebody = parse_block_body();
                elifs.emplace_back(econd, std::move(ebody));
            } else {
                advance();
                expect(TokenType::COLON, "':'");
                else_body = parse_block_body();
                break;
            }
        }
        expect_close(i, "'if'");
        auto s = make_stmt(StmtKind::If, i);
        s->cond = cond;
        s->aux_mut().then_body = std::move(then_body);
        s->aux_mut().elifs = std::move(elifs);
        s->aux_mut().else_body = std::move(else_body);
        return s;
    }

    StmtPtr parse_while() {
        Token w = advance();
        ExprPtr cond = parse_expr();
        expect(TokenType::COLON, "':'");
        auto body = parse_block_body();
        expect_close(w, "'while'");
        auto s = make_stmt(StmtKind::While, w);
        s->cond = cond;
        s->body = std::move(body);
        return s;
    }

    StmtPtr parse_for() {
        Token f = advance();
        if (!check(TokenType::IDENT)) {
            error(current(), "expected loop variable name after 'for'");
            return nullptr;
        }
        std::vector<std::string> vars;
        Token lv = advance();
        vars.push_back(lv.text);
        while (check(TokenType::COMMA)) {
            advance();
            if (!check(TokenType::IDENT)) {
                error(current(), "expected another loop variable name after ','");
                return nullptr;
            }
            vars.push_back(advance().text);
        }
        if (!check(TokenType::KW_IN)) {
            error(current(), "expected 'in' after loop variable");
            return nullptr;
        }
        advance();
        ExprPtr iter;
        if (check(TokenType::KW_THRU)) {
            Token thru_tok = advance();
            std::vector<ExprPtr> bounds;
            bounds.push_back(parse_expr());
            while (check(TokenType::COMMA)) {
                advance();
                bounds.push_back(parse_expr());
            }
            if (bounds.size() > 3) error(thru_tok, "'thru' takes one to three numbers: thru stop, thru start, stop, or thru start, stop, step");
            iter = call_expr(thru_tok, "range", std::move(bounds));
        } else {
            iter = parse_expr();
        }
        expect(TokenType::COLON, "':'");
        auto body = parse_block_body();
        expect_close(f, "'for'");
        auto s = make_stmt(StmtKind::For, f);
        std::string loop_var = vars[0];
        if (vars.size() > 1) {
            loop_var = "$u" + std::to_string(++synth_counter_);
            body.insert(body.begin(), unpack_stmt(lv, vars, loop_var));
        }
        s->aux_mut().loop_var = loop_var;
        s->aux_mut().iterable = iter;
        s->body = std::move(body);
        return s;
    }

    ExprPtr ident_expr(const Token& at, const std::string& name) {
        auto e = make_expr(ExprKind::Ident, at);
        e->name = name;
        return e;
    }

    ExprPtr int_expr(const Token& at, long long value) {
        auto e = make_expr(ExprKind::Int, at);
        e->int_val = value;
        return e;
    }

    ExprPtr call_expr(const Token& at, const std::string& name, std::vector<ExprPtr> args) {
        auto ce = make_expr(ExprKind::Call, at);
        ce->kids_mut().callee = ident_expr(at, name);
        ce->kids_mut().args = std::move(args);
        return seal(ce);
    }

    ExprPtr binary_expr(const Token& at, TokenType op, ExprPtr left, ExprPtr right) {
        auto e = make_expr(ExprKind::Binary, at);
        e->op = op;
        e->kids_mut().left = std::move(left);
        e->kids_mut().right = std::move(right);
        return seal(e);
    }

    StmtPtr make_assign_stmt(const Token& at, ExprPtr target, ExprPtr value) {
        auto s = make_stmt(StmtKind::VarDecl, at);
        auto ae = make_expr(ExprKind::Assign, at);
        ae->kids_mut().target = std::move(target);
        ae->kids_mut().value = std::move(value);
        s->expr = ae;
        return s;
    }

    StmtPtr unpack_stmt(const Token& at, const std::vector<std::string>& names, const std::string& source) {
        auto lhs = make_expr(ExprKind::VectorLiteral, at);
        for (const auto& n : names) lhs->kids_mut().elements.push_back(ident_expr(at, n));
        return make_assign_stmt(at, lhs, ident_expr(at, source));
    }

    StmtPtr make_multi_assign(const Token& start, const Token& eq, std::vector<ExprPtr>& targets, std::vector<ExprPtr>& values) {
        bool all_names = true;
        for (const auto& t : targets) {
            if (!t || (t->kind != ExprKind::Ident && t->kind != ExprKind::Index && t->kind != ExprKind::Member)) {
                error(eq, "every target before '=' must be a variable, an element like v[0], or a field like me::x");
                return nullptr;
            }
            if (t->kind != ExprKind::Ident) all_names = false;
        }
        if (values.size() != 1 && values.size() != targets.size()) {
            error(eq, "assigning to " + std::to_string(targets.size()) + " targets needs either one value to unpack or " +
                      std::to_string(targets.size()) + " values, but there are " + std::to_string(values.size()));
            return nullptr;
        }
        if (all_names) {
            auto lhs = make_expr(ExprKind::VectorLiteral, start);
            lhs->kids_mut().elements = targets;
            ExprPtr rhs;
            if (values.size() == 1) {
                rhs = values[0];
            } else {
                rhs = make_expr(ExprKind::VectorLiteral, start);
                rhs->kids_mut().elements = values;
            }
            return make_assign_stmt(start, lhs, rhs);
        }
        auto block = make_stmt(StmtKind::Block, start);
        if (values.size() == 1) {
            const std::string tmp = "$t" + std::to_string(++synth_counter_);
            block->body.push_back(make_assign_stmt(start, ident_expr(start, tmp), values[0]));
            for (size_t i = 0; i < targets.size(); i++) {
                auto ie = make_expr(ExprKind::Index, start);
                ie->kids_mut().object = ident_expr(start, tmp);
                ie->kids_mut().index = int_expr(start, static_cast<long long>(i));
                block->body.push_back(make_assign_stmt(start, targets[i], seal(ie)));
            }
        } else {
            std::vector<std::string> temps;
            for (size_t i = 0; i < values.size(); i++) {
                temps.push_back("$t" + std::to_string(++synth_counter_));
                block->body.push_back(make_assign_stmt(start, ident_expr(start, temps.back()), values[i]));
            }
            for (size_t i = 0; i < targets.size(); i++)
                block->body.push_back(make_assign_stmt(start, targets[i], ident_expr(start, temps[i])));
        }
        return block;
    }

    static bool assign_like(TokenType t) {
        return t == TokenType::ASSIGN || t == TokenType::PLUS_EQ || t == TokenType::MINUS_EQ ||
               t == TokenType::STAR_EQ || t == TokenType::SLASH_EQ || t == TokenType::PERCENT_EQ;
    }

    bool colon_before_semi(size_t from) const {
        int depth = 0;
        for (size_t i = from; i < tokens_.size(); ++i) {
            const TokenType t = tokens_[i].type;
            if (t == TokenType::SEMI || t == TokenType::EXT || t == TokenType::END_OF_FILE) return false;
            if (t == TokenType::LPAREN || t == TokenType::LBRACKET || t == TokenType::LBRACE) depth++;
            else if (t == TokenType::RPAREN || t == TokenType::RBRACKET || t == TokenType::RBRACE) depth--;
            else if (t == TokenType::COLON && depth == 0) return true;
        }
        return false;
    }

    bool looks_like_match() const {
        const TokenType next = peek(1).type;
        if (assign_like(next) || next == TokenType::DCOLON || next == TokenType::DOT || next == TokenType::COLON || next == TokenType::SEMI) return false;
        return colon_before_semi(pos_ + 1);
    }

    bool is_case_start() const {
        if (!check(TokenType::IDENT) || current().text != "case") return false;
        const TokenType next = peek(1).type;
        if (assign_like(next) || next == TokenType::DCOLON || next == TokenType::DOT || next == TokenType::COLON || next == TokenType::SEMI) return false;
        return colon_before_semi(pos_ + 1);
    }

    std::vector<StmtPtr> parse_case_body() {
        std::vector<StmtPtr> body;
        std::vector<StmtPtr> outer = std::move(hoisted_);
        hoisted_.clear();
        while (!at_end() && !check(TokenType::EXT) && !check(TokenType::KW_ELSE) && !is_case_start()) {
            auto st = parse_stmt();
            for (auto& h : hoisted_) body.push_back(h);
            hoisted_.clear();
            if (st) body.push_back(st);
        }
        hoisted_ = std::move(outer);
        return body;
    }

    StmtPtr parse_match() {
        Token m = advance();
        ExprPtr subject = parse_expr();
        expect(TokenType::COLON, "':'");
        const std::string tmp = "$m" + std::to_string(++synth_counter_);
        std::vector<std::pair<ExprPtr, std::vector<StmtPtr>>> arms;
        std::vector<StmtPtr> else_body;
        bool has_else = false;
        while (!at_end() && !check(TokenType::EXT)) {
            if (is_case_start()) {
                Token c = advance();
                ExprPtr cond;
                while (true) {
                    ExprPtr pattern = parse_expr();
                    ExprPtr test = binary_expr(c, TokenType::EQ, ident_expr(c, tmp), pattern);
                    cond = cond ? binary_expr(c, TokenType::OR, cond, test) : test;
                    if (check(TokenType::COMMA)) {
                        advance();
                        continue;
                    }
                    break;
                }
                expect(TokenType::COLON, "':'");
                arms.emplace_back(cond, parse_case_body());
            } else if (check(TokenType::KW_ELSE)) {
                if (has_else) error(current(), "a match block can have only one 'else'");
                advance();
                expect(TokenType::COLON, "':'");
                else_body = parse_case_body();
                has_else = true;
            } else {
                error(current(), "expected 'case' or 'else' inside a match block but got '" + current().text + "'");
                advance();
            }
        }
        expect_close(m, "'match'");
        if (arms.empty()) {
            error(m, "a match block needs at least one 'case'");
            return nullptr;
        }
        auto block = make_stmt(StmtKind::Block, m);
        block->body.push_back(make_assign_stmt(m, ident_expr(m, tmp), subject));
        auto first = make_stmt(StmtKind::If, m);
        first->cond = arms[0].first;
        first->aux_mut().then_body = std::move(arms[0].second);
        for (size_t i = 1; i < arms.size(); i++) first->aux_mut().elifs.emplace_back(arms[i].first, std::move(arms[i].second));
        first->aux_mut().else_body = std::move(else_body);
        block->body.push_back(first);
        return block;
    }


    StmtPtr parse_return() {
        Token r = advance();
        ExprPtr value = nullptr;
        if (!check(TokenType::SEMI)) {
            value = parse_expr();
        }
        expect(TokenType::SEMI, "';'");
        if (is_ternary(value)) return lower_ternary_return(r, value);
        auto s = make_stmt(StmtKind::Return, r);
        s->ret_value = value;
        return s;
    }

    static bool is_ternary(const ExprPtr& e) {
        return e && e->kind == ExprKind::Call && e->kids().callee && e->kids().callee->kind == ExprKind::Ident &&
               e->kids().callee->name == "__ternary" && e->kids().args.size() == 3;
    }

    StmtPtr lower_ternary_return(const Token& at, const ExprPtr& e) {
        if (!is_ternary(e)) {
            auto s = make_stmt(StmtKind::Return, at);
            s->ret_value = e;
            return s;
        }
        auto s = make_stmt(StmtKind::If, at);
        s->cond = e->kids().args[0];
        s->aux_mut().then_body.push_back(lower_ternary_return(at, e->kids().args[1]));
        s->aux_mut().else_body.push_back(lower_ternary_return(at, e->kids().args[2]));
        return s;
    }

    StmtPtr lower_ternary_assign(const Token& at, const ExprPtr& target, const ExprPtr& e) {
        if (!is_ternary(e)) return make_assign_stmt(at, target, e);
        auto s = make_stmt(StmtKind::If, at);
        s->cond = e->kids().args[0];
        s->aux_mut().then_body.push_back(lower_ternary_assign(at, target, e->kids().args[1]));
        s->aux_mut().else_body.push_back(lower_ternary_assign(at, target, e->kids().args[2]));
        return s;
    }

    StmtPtr parse_expr_or_vardecl() {
        Token start = current();
        ExprPtr e = parse_expr();
        if (check(TokenType::COMMA)) {
            std::vector<ExprPtr> targets{e};
            while (check(TokenType::COMMA)) {
                advance();
                targets.push_back(parse_expr());
            }
            if (!check(TokenType::ASSIGN)) {
                error(current(), "expected '=' after a list of targets, like a, b = b, a");
                skip_statement();
                return nullptr;
            }
            Token eq = advance();
            std::vector<ExprPtr> values{parse_expr()};
            while (check(TokenType::COMMA)) {
                advance();
                values.push_back(parse_expr());
            }
            expect(TokenType::SEMI, "';'");
            return make_multi_assign(start, eq, targets, values);
        }
        if (check(TokenType::ASSIGN)) {
            Token eq = advance();
            ExprPtr value = parse_expr();
            expect(TokenType::SEMI, "';'");
            if (is_ternary(value) && e && e->kind == ExprKind::Ident) return lower_ternary_assign(start, e, value);
            auto s = make_stmt(StmtKind::VarDecl, start);
            auto ae = make_expr(ExprKind::Assign, eq);
            ae->kids_mut().target = e;
            ae->kids_mut().value = value;
            s->expr = ae;
            return s;
        }
        if (check(TokenType::PLUS_EQ) || check(TokenType::MINUS_EQ) || check(TokenType::STAR_EQ) ||
            check(TokenType::SLASH_EQ) || check(TokenType::PERCENT_EQ)) {
            Token op = advance();
            ExprPtr value = parse_expr();
            expect(TokenType::SEMI, "';'");
            if (op.type != TokenType::PLUS_EQ && op.type != TokenType::MINUS_EQ && is_repeatable_target(e)) {
                const TokenType arith = op.type == TokenType::STAR_EQ ? TokenType::STAR
                                      : op.type == TokenType::SLASH_EQ ? TokenType::SLASH
                                      : TokenType::PERCENT;
                auto bin = make_expr(ExprKind::Binary, op);
                bin->op = arith;
                bin->kids_mut().left = clone_repeatable(e);
                bin->kids_mut().right = value;
                auto assign = make_expr(ExprKind::Assign, op);
                assign->kids_mut().target = e;
                assign->kids_mut().value = seal(bin);
                auto vs = make_stmt(StmtKind::VarDecl, start);
                vs->expr = assign;
                return vs;
            }
            auto s = make_stmt(StmtKind::ExprStmt, start);
            auto ae = make_expr(ExprKind::CompoundAssign, op);
            ae->op = op.type;
            ae->kids_mut().target = e;
            ae->kids_mut().value = value;
            s->expr = ae;
            return s;
        }
        expect(TokenType::SEMI, "';'");
        auto s = make_stmt(StmtKind::ExprStmt, start);
        s->expr = group_output_items(e);
        return s;
    }

    static bool is_repeatable_target(const ExprPtr& e) {
        if (!e) return false;
        switch (e->kind) {
            case ExprKind::Ident:
            case ExprKind::Int:
            case ExprKind::Float:
                return true;
            case ExprKind::Member:
                return is_repeatable_target(e->kids().object);
            case ExprKind::Index:
                return is_repeatable_target(e->kids().object) && is_repeatable_target(e->kids().index);
            case ExprKind::Binary:
                return (e->op == TokenType::PLUS || e->op == TokenType::MINUS || e->op == TokenType::STAR) &&
                       is_repeatable_target(e->kids().left) && is_repeatable_target(e->kids().right);
            default:
                return false;
        }
    }

    ExprPtr clone_repeatable(const ExprPtr& e) {
        if (!e) return nullptr;
        auto c = std::make_shared<Expr>(*e);
        c->kids_mut().object = clone_repeatable(e->kids_mut().object);
        c->kids_mut().index = clone_repeatable(e->kids_mut().index);
        c->kids_mut().left = clone_repeatable(e->kids_mut().left);
        c->kids_mut().right = clone_repeatable(e->kids_mut().right);
        return c;
    }

    bool is_output_sink(const ExprPtr& e) const {
        if (!e) return false;
        if (e->kind == ExprKind::Member) return e->name == "out";
        if (e->kind == ExprKind::Ident) return out_aliases_.count(e->name) > 0;
        return false;
    }

    static bool is_item_operator(TokenType t) {
        return t == TokenType::GT || t == TokenType::LT || t == TokenType::GE || t == TokenType::LE ||
               t == TokenType::EQ || t == TokenType::NEQ || t == TokenType::AND || t == TokenType::OR;
    }

    ExprPtr group_output_items(const ExprPtr& e) {
        std::vector<ExprPtr> spine;
        ExprPtr cur = e;
        while (cur && cur->kind == ExprKind::Binary && is_item_operator(cur->op)) {
            spine.push_back(cur);
            cur = cur->kids().left;
        }
        if (spine.empty() || !is_output_sink(cur) || spine.back()->op != TokenType::GT) return e;
        bool folds = false;
        for (const auto& n : spine) if (n->op != TokenType::GT) folds = true;
        if (!folds) return e;
        std::vector<ExprPtr> items;
        std::vector<NodeTok> arrows;
        for (size_t i = spine.size(); i-- > 0;) {
            const ExprPtr& n = spine[i];
            if (n->op == TokenType::GT) {
                items.push_back(n->kids().right);
                arrows.push_back(n->tok);
                continue;
            }
            auto f = make_expr(ExprKind::Binary, n->tok);
            f->op = n->op;
            f->kids_mut().left = items.back();
            f->kids_mut().right = n->kids_mut().right;
            items.back() = seal(f);
        }
        ExprPtr result = cur;
        for (size_t k = 0; k < items.size(); k++) {
            auto g = make_expr(ExprKind::Binary, arrows[k]);
            g->op = TokenType::GT;
            g->kids_mut().left = result;
            g->kids_mut().right = items[k];
            result = seal(g);
        }
        return result;
    }

    std::vector<StmtPtr> parse_block_body() {
        std::vector<StmtPtr> body;
        std::vector<StmtPtr> outer = std::move(hoisted_);
        hoisted_.clear();
        while (!at_end()) {
            if (check(TokenType::EXT)) break;
            if (check(TokenType::KW_ELIF) || check(TokenType::KW_ELSE)) break;
            if (check(TokenType::KW_CATCH)) break;
            auto s = parse_stmt();
            for (auto& h : hoisted_) body.push_back(h);
            hoisted_.clear();
            if (s) body.push_back(s);
        }
        hoisted_ = std::move(outer);
        return body;
    }


    ExprPtr parse_expr() {
        DepthScope depth(expression_depth_, "expression");
        return parse_ternary();
    }

    bool same_line_as_previous() const {
        return pos_ > 0 && pos_ <= tokens_.size() && tokens_[pos_ - 1].line == current().line;
    }

    ExprPtr parse_ternary() {
        ExprPtr cond = parse_or();
        if (check(TokenType::QUESTION)) {
            Token q = advance();
            ExprPtr when_true = parse_ternary();
            expect(TokenType::COLON, "':'");
            ExprPtr when_false = parse_ternary();
            return call_expr(q, "__ternary", {cond, when_true, when_false});
        }
        if (check(TokenType::KW_IF) && same_line_as_previous()) {
            Token t = advance();
            ExprPtr test = parse_or();
            if (!check(TokenType::KW_ELSE)) {
                error(current(), "expected 'else' to finish the conditional expression (value if test else other)");
                return cond;
            }
            advance();
            ExprPtr when_false = parse_ternary();
            return call_expr(t, "__ternary", {test, cond, when_false});
        }
        return cond;
    }

    ExprPtr parse_or() {
        ExprPtr left = parse_and();
        while (check(TokenType::OR)) {
            Token op = advance();
            ExprPtr right = parse_and();
            auto e = make_expr(ExprKind::Binary, op);
            e->op = op.type;
            e->kids_mut().left = left;
            e->kids_mut().right = right;
            left = seal(e);
        }
        return left;
    }

    ExprPtr parse_and() {
        ExprPtr left = parse_equality();
        while (check(TokenType::AND)) {
            Token op = advance();
            ExprPtr right = parse_equality();
            auto e = make_expr(ExprKind::Binary, op);
            e->op = op.type;
            e->kids_mut().left = left;
            e->kids_mut().right = right;
            left = seal(e);
        }
        return left;
    }

    ExprPtr parse_equality() {
        ExprPtr left = parse_comparison();
        while (check(TokenType::EQ) || check(TokenType::NEQ)) {
            Token op = advance();
            ExprPtr right = parse_comparison();
            auto e = make_expr(ExprKind::Binary, op);
            e->op = op.type;
            e->kids_mut().left = left;
            e->kids_mut().right = right;
            left = seal(e);
        }
        return left;
    }

    ExprPtr parse_comparison() {
        ExprPtr left = parse_bitor();
        while (true) {
            if (check_any({TokenType::LT, TokenType::GT, TokenType::LE, TokenType::GE})) {
                Token op = advance();
                ExprPtr right = parse_bitor();
                left = binary_expr(op, op.type, left, right);
                continue;
            }
            if (check(TokenType::KW_IN)) {
                Token op = advance();
                ExprPtr right = parse_bitor();
                left = call_expr(op, "__in", {right, left});
                continue;
            }
            if (check(TokenType::NOT) && peek(1).type == TokenType::KW_IN) {
                Token op = advance();
                advance();
                ExprPtr right = parse_bitor();
                auto inner = call_expr(op, "__in", {right, left});
                auto neg = make_expr(ExprKind::Unary, op);
                neg->op = TokenType::NOT;
                neg->kids_mut().operand = inner;
                left = seal(neg);
                continue;
            }
            break;
        }
        return left;
    }

    ExprPtr parse_bitor() {
        ExprPtr left = parse_bitxor();
        while (check(TokenType::PIPE)) {
            Token op = advance();
            ExprPtr right = parse_bitxor();
            left = call_expr(op, "__bor", {left, right});
        }
        return left;
    }

    ExprPtr parse_bitxor() {
        ExprPtr left = parse_bitand();
        while (check(TokenType::CARET)) {
            Token op = advance();
            ExprPtr right = parse_bitand();
            left = call_expr(op, "__bxor", {left, right});
        }
        return left;
    }

    ExprPtr parse_bitand() {
        ExprPtr left = parse_shift();
        while (check(TokenType::AMP)) {
            Token op = advance();
            ExprPtr right = parse_shift();
            left = call_expr(op, "__band", {left, right});
        }
        return left;
    }

    ExprPtr parse_shift() {
        ExprPtr left = parse_additive();
        while (check(TokenType::SHL) || check(TokenType::SHR)) {
            Token op = advance();
            ExprPtr right = parse_additive();
            left = call_expr(op, op.type == TokenType::SHL ? "__shl" : "__shr", {left, right});
        }
        return left;
    }

    ExprPtr parse_additive() {
        ExprPtr left = parse_multiplicative();
        while (check(TokenType::PLUS) || check(TokenType::MINUS)) {
            Token op = advance();
            ExprPtr right = parse_multiplicative();
            auto e = make_expr(ExprKind::Binary, op);
            e->op = op.type;
            e->kids_mut().left = left;
            e->kids_mut().right = right;
            left = seal(e);
        }
        return left;
    }

    ExprPtr parse_multiplicative() {
        ExprPtr left = parse_unary();
        while (check_any({TokenType::STAR, TokenType::SLASH, TokenType::PERCENT, TokenType::SLASHSLASH})) {
            Token op = advance();
            ExprPtr right = parse_unary();
            if (op.type == TokenType::SLASHSLASH) {
                left = call_expr(op, "__floordiv", {left, right});
                continue;
            }
            auto e = make_expr(ExprKind::Binary, op);
            e->op = op.type;
            e->kids_mut().left = left;
            e->kids_mut().right = right;
            left = seal(e);
        }
        return left;
    }

    ExprPtr parse_unary() {
        DepthScope depth(unary_depth_, "unary expression");
        if (check(TokenType::NOT) && current().text == "not") {
            Token op = advance();
            ExprPtr operand = parse_equality();
            auto e = make_expr(ExprKind::Unary, op);
            e->op = TokenType::NOT;
            e->kids_mut().operand = operand;
            return seal(e);
        }
        if (check(TokenType::NOT) || check(TokenType::MINUS)) {
            Token op = advance();
            ExprPtr operand = parse_unary();
            auto e = make_expr(ExprKind::Unary, op);
            e->op = op.type;
            e->kids_mut().operand = operand;
            return seal(e);
        }
        if (check(TokenType::PLUS)) {
            Token op = advance();
            ExprPtr operand = parse_unary();
            if (operand && (operand->kind == ExprKind::Int || operand->kind == ExprKind::Float)) return operand;
            return call_expr(op, "__pos", {operand});
        }
        if (check(TokenType::TILDE)) {
            Token op = advance();
            ExprPtr operand = parse_unary();
            return call_expr(op, "__bnot", {operand});
        }
        return parse_power();
    }

    ExprPtr parse_power() {
        ExprPtr base = parse_postfix();
        if (check(TokenType::STARSTAR)) {
            Token op = advance();
            ExprPtr exponent = parse_unary();
            return call_expr(op, "__pow", {base, exponent});
        }
        return base;
    }

    bool paren_lambda_ahead() const {
        size_t i = pos_ + 1;
        if (i < tokens_.size() && tokens_[i].type == TokenType::RPAREN)
            return i + 1 < tokens_.size() && tokens_[i + 1].type == TokenType::ARROW;
        while (i < tokens_.size() && tokens_[i].type == TokenType::IDENT) {
            ++i;
            if (i < tokens_.size() && tokens_[i].type == TokenType::COMMA) { ++i; continue; }
            break;
        }
        return i + 1 < tokens_.size() && tokens_[i].type == TokenType::RPAREN && tokens_[i + 1].type == TokenType::ARROW;
    }

    ExprPtr finish_lambda(const Token& at, const std::vector<std::string>& params) {
        std::vector<StmtPtr> outer = std::move(hoisted_);
        hoisted_.clear();
        ExprPtr body = parse_expr();
        std::vector<StmtPtr> inner = std::move(hoisted_);
        hoisted_ = std::move(outer);
        const std::string name = "$lam" + std::to_string(++synth_counter_);
        auto fs = make_stmt(StmtKind::FuncDecl, at);
        fs->aux_mut().func_name = name;
        fs->aux_mut().params = params;
        for (auto& h : inner) fs->body.push_back(h);
        auto ret = make_stmt(StmtKind::Return, at);
        ret->ret_value = body;
        fs->body.push_back(ret);
        hoisted_.push_back(fs);
        return ident_expr(at, name);
    }

    ExprPtr parse_lambda_keyword() {
        Token lt = advance();
        std::vector<std::string> params;
        while (check(TokenType::IDENT)) {
            params.push_back(advance().text);
            if (check(TokenType::COMMA)) advance();
            else break;
        }
        expect(TokenType::COLON, "':' after the lambda parameters");
        return finish_lambda(lt, params);
    }

    ExprPtr finish_comprehension(const Token& at, size_t mark, ExprPtr elem, ExprPtr key, ExprPtr value) {
        struct Clause {
            bool is_for = false;
            std::vector<std::string> vars;
            ExprPtr expr;
            Token tok;
        };
        std::vector<Clause> clauses;
        while (check(TokenType::KW_FOR) || (check(TokenType::KW_IF) && !clauses.empty())) {
            Clause c;
            c.tok = current();
            if (check(TokenType::KW_FOR)) {
                advance();
                c.is_for = true;
                if (!check(TokenType::IDENT)) {
                    error(current(), "expected a loop variable name after 'for' in the comprehension");
                    break;
                }
                c.vars.push_back(advance().text);
                bool bad = false;
                while (check(TokenType::COMMA)) {
                    advance();
                    if (!check(TokenType::IDENT)) {
                        error(current(), "expected another loop variable name after ','");
                        bad = true;
                        break;
                    }
                    c.vars.push_back(advance().text);
                }
                if (bad) break;
                if (!check(TokenType::KW_IN)) {
                    error(current(), "expected 'in' after the loop variable in the comprehension");
                    break;
                }
                advance();
                c.expr = parse_or();
            } else {
                advance();
                c.expr = parse_or();
            }
            clauses.push_back(std::move(c));
        }
        std::vector<StmtPtr> inner(hoisted_.begin() + static_cast<std::ptrdiff_t>(mark), hoisted_.end());
        hoisted_.erase(hoisted_.begin() + static_cast<std::ptrdiff_t>(mark), hoisted_.end());
        const std::string name = "$comp" + std::to_string(++synth_counter_);
        const std::string out = "$out";
        std::vector<StmtPtr> stmts;
        if (key) {
            auto ie = make_expr(ExprKind::Index, at);
            ie->kids_mut().object = ident_expr(at, out);
            ie->kids_mut().index = key;
            stmts.push_back(make_assign_stmt(at, seal(ie), value));
        } else {
            auto es = make_stmt(StmtKind::ExprStmt, at);
            es->expr = call_expr(at, "__append", {ident_expr(at, out), elem});
            stmts.push_back(es);
        }
        for (size_t i = clauses.size(); i-- > 0;) {
            Clause& c = clauses[i];
            if (c.is_for) {
                auto fs = make_stmt(StmtKind::For, c.tok);
                std::string loop_var = c.vars[0];
                if (c.vars.size() > 1) {
                    loop_var = "$u" + std::to_string(++synth_counter_);
                    stmts.insert(stmts.begin(), unpack_stmt(c.tok, c.vars, loop_var));
                }
                fs->aux_mut().loop_var = loop_var;
                fs->aux_mut().iterable = c.expr;
                fs->body = std::move(stmts);
                stmts.clear();
                stmts.push_back(fs);
            } else {
                auto is = make_stmt(StmtKind::If, c.tok);
                is->cond = c.expr;
                is->aux_mut().then_body = std::move(stmts);
                stmts.clear();
                stmts.push_back(is);
            }
        }
        auto fs = make_stmt(StmtKind::FuncDecl, at);
        fs->aux_mut().func_name = name;
        for (auto& h : inner) fs->body.push_back(h);
        ExprPtr init = key ? make_expr(ExprKind::DictLiteral, at) : make_expr(ExprKind::VectorLiteral, at);
        fs->body.push_back(make_assign_stmt(at, ident_expr(at, out), init));
        for (auto& st : stmts) fs->body.push_back(st);
        auto ret = make_stmt(StmtKind::Return, at);
        ret->ret_value = ident_expr(at, out);
        fs->body.push_back(ret);
        hoisted_.push_back(fs);
        return call_expr(at, name, {});
    }

    ExprPtr parse_postfix() {
        ExprPtr e = parse_primary();
        while (true) {
            if (check(TokenType::LPAREN)) {
                Token lp = advance();
                std::vector<ExprPtr> args;
                bool seen_keyword = false;
                while (!check(TokenType::RPAREN)) {
                    if (check(TokenType::IDENT) && peek(1).type == TokenType::ASSIGN) {
                        Token kw = advance();
                        advance();
                        auto key = make_expr(ExprKind::String, kw);
                        key->str_val = kw.text;
                        ExprPtr value = parse_expr();
                        args.push_back(call_expr(kw, "__kw", {key, value}));
                        seen_keyword = true;
                    } else {
                        if (seen_keyword) error(current(), "a positional argument cannot come after a keyword argument (name=value)");
                        args.push_back(parse_expr());
                    }
                    if (check(TokenType::COMMA)) {
                        advance();
                        if (check(TokenType::RPAREN)) break;
                    } else {
                        break;
                    }
                }
                expect(TokenType::RPAREN, "')'");
                auto ce = make_expr(ExprKind::Call, lp);
                ce->kids_mut().callee = e;
                ce->kids_mut().args = std::move(args);
                e = seal(ce);
            } else if (check(TokenType::DCOLON) || check(TokenType::DOT)) {
                bool legacy_dot = check(TokenType::DOT);
                Token accessor = advance();
                if (legacy_dot) {
                    const bool is_module_name = e && e->kind == ExprKind::Ident && as_names_.count(e->name) > 0;
                    const bool is_method_call = check(TokenType::IDENT) && peek(1).type == TokenType::LPAREN;
                    if (is_method_call && !is_module_name) {
                        const std::string method = current().text;
                        const std::string object = (e && e->kind == ExprKind::Ident) ? e->name : std::string("value");
                        std::string use;
                        if (method == "add" || method == "append" || method == "push") use = "bc::push(" + object + ", item)";
                        else if (method == "len" || method == "length" || method == "size") use = "bc::len(" + object + ")";
                        else if (method == "sort") use = "bc::sort(" + object + ")";
                        else if (method == "reverse") use = "bc::reverse(" + object + ")";
                        warn(accessor, "values have no methods in CSy, so '" + object + "." + method + "(...)' will not work" +
                                       (use.empty() ? std::string(" - call a function from the basic module instead, for example bc::push(items, x)")
                                                    : " - use " + use + " instead"));
                    } else {
                        warn(accessor, "'.' is the old CSy member access - use '::' instead (e.g. bc::out, not bc.out)");
                    }
                }
                if (!check(TokenType::IDENT)) {
                    error(current(), "expected member name after '::'");
                    break;
                }
                Token name = advance();
                auto me = make_expr(ExprKind::Member, name);
                me->kids_mut().object = e;
                me->name = name.text;
                e = seal(me);
            } else if (check(TokenType::LBRACKET)) {
                Token bracket = advance();
                ExprPtr start;
                ExprPtr stop;
                bool is_slice = false;
                if (!check(TokenType::COLON)) start = parse_expr();
                if (check(TokenType::COLON)) {
                    is_slice = true;
                    advance();
                    if (!check(TokenType::RBRACKET) && !check(TokenType::COLON)) stop = parse_expr();
                    if (check(TokenType::COLON)) {
                        error(current(), "slices with a step (v[a:b:c]) are not supported");
                        advance();
                        if (!check(TokenType::RBRACKET)) parse_expr();
                    }
                }
                expect(TokenType::RBRACKET, "']'");
                if (is_slice) {
                    ExprPtr from = start ? start : make_expr(ExprKind::None, bracket);
                    ExprPtr to = stop ? stop : make_expr(ExprKind::None, bracket);
                    e = call_expr(bracket, "__slice", {e, from, to});
                } else {
                    auto ie = make_expr(ExprKind::Index, bracket);
                    ie->kids_mut().object = e;
                    ie->kids_mut().index = start;
                    e = seal(ie);
                }
            } else {
                break;
            }
        }
        return e;
    }

    ExprPtr parse_primary() {
        const Token& t = current();
        switch (t.type) {
            case TokenType::INT: {
                advance();
                auto e = make_expr(ExprKind::Int, t);
                try { e->int_val = std::stoll(t.text); }
                catch (...) {
                    error(t, "integer literal '" + (t.text.size() > 40 ? t.text.substr(0, 40) + "..." : t.text) +
                             "' does not fit in a 64-bit int (range -9223372036854775807..9223372036854775807)");
                }
                return e;
            }
            case TokenType::FLOAT: {
                advance();
                auto e = make_expr(ExprKind::Float, t);
                try { e->float_val = std::stod(t.text); }
                catch (...) {
                    error(t, "number literal '" + (t.text.size() > 40 ? t.text.substr(0, 40) + "..." : t.text) +
                             "' is outside the range of a 64-bit float");
                }
                return e;
            }
            case TokenType::STRING: {
                advance();
                auto e = make_expr(ExprKind::String, t);
                e->str_val = t.text;
                return e;
            }
            case TokenType::KW_TRUE: {
                advance();
                auto e = make_expr(ExprKind::Bool, t);
                e->bool_val = true;
                return e;
            }
            case TokenType::KW_FALSE: {
                advance();
                auto e = make_expr(ExprKind::Bool, t);
                e->bool_val = false;
                return e;
            }
            case TokenType::KW_NONE: {
                advance();
                return make_expr(ExprKind::None, t);
            }
            case TokenType::IDENT: {
                if (t.text == "lambda" && (peek(1).type == TokenType::IDENT || peek(1).type == TokenType::COLON))
                    return parse_lambda_keyword();
                if (peek(1).type == TokenType::ARROW) {
                    Token param = advance();
                    advance();
                    return finish_lambda(param, {param.text});
                }
                advance();
                auto e = make_expr(ExprKind::Ident, t);
                e->name = t.text;
                return e;
            }
            case TokenType::LPAREN: {
                if (paren_lambda_ahead()) {
                    Token lp = advance();
                    std::vector<std::string> params;
                    while (check(TokenType::IDENT)) {
                        params.push_back(advance().text);
                        if (check(TokenType::COMMA)) advance();
                        else break;
                    }
                    expect(TokenType::RPAREN, "')'");
                    expect(TokenType::ARROW, "'=>'");
                    return finish_lambda(lp, params);
                }
                advance();
                ExprPtr e = parse_expr();
                expect(TokenType::RPAREN, "')'");
                return e;
            }
            case TokenType::LBRACKET: {
                advance();
                const size_t mark = hoisted_.size();
                std::vector<ExprPtr> elements;
                while (!check(TokenType::RBRACKET)) {
                    elements.push_back(parse_expr());
                    if (elements.size() == 1 && check(TokenType::KW_FOR)) {
                        ExprPtr comp = finish_comprehension(t, mark, elements[0], nullptr, nullptr);
                        expect(TokenType::RBRACKET, "']'");
                        return comp;
                    }
                    if (check(TokenType::COMMA)) {
                        advance();
                        if (check(TokenType::RBRACKET)) break;
                    } else {
                        break;
                    }
                }
                expect(TokenType::RBRACKET, "']'");
                auto e = make_expr(ExprKind::VectorLiteral, t);
                e->kids_mut().elements = std::move(elements);
                return e;
            }
            case TokenType::LBRACE: {
                advance();
                const size_t mark = hoisted_.size();
                std::vector<std::pair<ExprPtr, ExprPtr>> pairs;
                while (!check(TokenType::RBRACE)) {
                    ExprPtr key = parse_expr();
                    expect(TokenType::COLON, "':'");
                    ExprPtr val = parse_expr();
                    if (pairs.empty() && check(TokenType::KW_FOR)) {
                        ExprPtr comp = finish_comprehension(t, mark, nullptr, key, val);
                        expect(TokenType::RBRACE, "'}'");
                        return comp;
                    }
                    pairs.push_back({key, val});
                    if (check(TokenType::COMMA)) {
                        advance();
                        if (check(TokenType::RBRACE)) break;
                    } else {
                        break;
                    }
                }
                expect(TokenType::RBRACE, "'}'");
                auto e = make_expr(ExprKind::DictLiteral, t);
                e->kids_mut().dict_pairs = std::move(pairs);
                return e;
            }
            default:
                error(t, "expected an expression but got '" + t.text + "'");
                advance();
                return make_expr(ExprKind::None, t);
        }
    }
};

ParseResult parse(const std::vector<Token>& tokens,
                  const std::string& file,
                  const std::string& source) {
    Parser p(tokens, file, source);
    return p.run();
}

}

