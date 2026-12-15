// Eligibility and type inference share the native specialization model.

class EligibilityScanner {
public:
    explicit EligibilityScanner(const std::unordered_map<std::string, FnInfo>& all_candidates)
        : candidates_(all_candidates) {}

    bool scan(FnInfo& fn) {
        current_fn_ = &fn;
        calls_.clear();
        ok_ = true;
        why_.clear();
        for (const auto& s : fn.decl->body) scan_stmt(s,  false);
        fn.calls_candidates = calls_;
        return ok_;
    }

private:
    const std::unordered_map<std::string, FnInfo>& candidates_;
    FnInfo* current_fn_ = nullptr;
    std::unordered_set<std::string> calls_;
    bool ok_ = true;

    std::string why_;
public:
    const std::string& why() const { return why_; }
private:
    void fail(const char* why = "uses a construct the native subset does not support") {
        if (ok_) why_ = why;
        ok_ = false;
    }
    bool fn_array_param(const std::string& name) const {
        return current_fn_ && current_fn_->array_params.count(name) != 0;
    }
    bool fn_opaque_param(const std::string& name) const {
        return current_fn_ && current_fn_->opaque_params.count(name) != 0;
    }

    void scan_stmt(const StmtPtr& s, bool cond_ctx) {
        if (!ok_ || !s) return;
        switch (s->kind) {
            case StmtKind::VarDecl:
                if (s->expr && s->expr->kind == ExprKind::Assign) {
                    if (!s->expr->kids().target) { fail(); return; }
                    if (s->expr->kids().target->kind == ExprKind::Index) scan_expr(s->expr->kids().target, false);
                    else if (s->expr->kids().target->kind != ExprKind::Ident ||
                             (fn_array_param(s->expr->kids().target->name) || fn_opaque_param(s->expr->kids().target->name))) {
                        fail("assigns to something other than a plain number variable or an f64_array element");
                        return;
                    }
                    scan_expr(s->expr->kids().value, false);
                } else {
                    fail("declaration that is not a plain assignment");
                }
                break;
            case StmtKind::ExprStmt:
                if (is_native_output(s->expr)) {
                    for (const auto& value : s->expr->kids().args)
                        if (value->kind != ExprKind::String) scan_expr(value, false);
                } else if (is_native_push(s->expr)) {
                    current_fn_->grows_vectors = true;
                    const auto& args = s->expr->kids().args;
                    if (args.size() != 2 || args[0]->kind != ExprKind::Ident) {
                        fail("native push needs a vector parameter"); return;
                    }
                    if (args[1]->kind != ExprKind::String && args[1]->kind != ExprKind::None)
                        scan_expr(args[1], false);
                } else if (s->expr && s->expr->kind == ExprKind::Call) {
                    scan_expr(s->expr, false);
                } else if (s->expr && s->expr->kind == ExprKind::CompoundAssign) {
                    if (!s->expr->kids().target ||
                        (s->expr->kids().target->kind != ExprKind::Ident &&
                         s->expr->kids().target->kind != ExprKind::Index)) { fail(); return; }
                    if (s->expr->op != TokenType::PLUS_EQ && s->expr->op != TokenType::MINUS_EQ &&
                        s->expr->op != TokenType::STAR_EQ && s->expr->op != TokenType::SLASH_EQ &&
                        s->expr->op != TokenType::PERCENT_EQ) {
                        fail("uses an unsupported compound assignment");
                        return;
                    }
                    if (s->expr->kids().target->kind == ExprKind::Index) {
                        scan_expr(s->expr->kids().target, false);
                    } else if ((fn_array_param(s->expr->kids().target->name) || fn_opaque_param(s->expr->kids().target->name))) { fail(); return; }
                    scan_expr(s->expr->kids().value, false);
                } else if (s->expr && s->expr->kind == ExprKind::Assign &&
                           s->expr->kids().target && s->expr->kids().target->kind == ExprKind::Index) {
                    scan_expr(s->expr->kids().target, false);
                    scan_expr(s->expr->kids().value, false);
                } else {
                    fail("has an output or expression statement outside the native subset");
                }
                break;
            case StmtKind::If:
                scan_expr(s->cond, true);
                for (const auto& bs : s->aux().then_body) scan_stmt(bs, cond_ctx);
                for (const auto& el : s->aux().elifs) {
                    scan_expr(el.first, true);
                    for (const auto& bs : el.second) scan_stmt(bs, cond_ctx);
                }
                for (const auto& bs : s->aux().else_body) scan_stmt(bs, cond_ctx);
                break;
            case StmtKind::While:
                scan_expr(s->cond, true);
                for (const auto& bs : s->body) scan_stmt(bs, cond_ctx);
                break;
            case StmtKind::For: {
                if (fn_opaque_param(s->aux().loop_var) || fn_array_param(s->aux().loop_var)) {
                    fail("replaces a vector parameter with a loop counter"); return;
                }
                auto& it = s->aux().iterable;
                if (!it || it->kind != ExprKind::Call || !it->kids().callee ||
                    it->kids().callee->kind != ExprKind::Ident || it->kids().callee->name != "range" ||
                    it->kids().args.size() != 1) {
                    fail("has a 'for' loop over something other than 'thru N' (e.g. a vector or string)");
                    return;
                }
                scan_expr(it->kids().args[0], false);
                for (const auto& bs : s->body) scan_stmt(bs, cond_ctx);
                break;
            }
            case StmtKind::Return:
                if (s->ret_value) scan_expr(s->ret_value, false);
                break;
            case StmtKind::Break:
            case StmtKind::Continue:
                break;
            default:
                fail("contains a nested function, try/catch, or other statement the native subset lacks");
                break;
        }
    }

    void scan_expr(const ExprPtr& e, bool cond_ctx) {
        if (!ok_ || !e) return;
        switch (e->kind) {
            case ExprKind::Int:
            case ExprKind::Float:
                break;
            case ExprKind::String: break;
            case ExprKind::Bool: break;
            case ExprKind::None: break;
            case ExprKind::VectorLiteral:
                for (const auto& item : e->kids().elements)
                    if (item->kind != ExprKind::String && item->kind != ExprKind::None) scan_expr(item, false);
                break;
            case ExprKind::DictLiteral:
                for (const auto& [key, value] : e->kids().dict_pairs) {
                    scan_expr(key, false);
                    scan_expr(value, false);
                }
                break;
            case ExprKind::Member:
                fail("uses member access (bc::name or object.field)");
                break;
            case ExprKind::Index:
                if (!e->kids().object || (e->kids().object->kind != ExprKind::Ident &&
                                           e->kids().object->kind != ExprKind::Index)) {
                    fail("indexes something that is not a named array or nested vector access");
                    return;
                }
                if (e->kids().object->kind == ExprKind::Index) scan_expr(e->kids().object, false);
                scan_expr(e->kids().index, false);
                break;
            case ExprKind::Ident: break;
            case ExprKind::Unary:
                if (e->op == TokenType::NOT) {
                    scan_expr(e->kids().operand, true);
                } else if (e->op == TokenType::MINUS) {
                    scan_expr(e->kids().operand, false);
                } else {
                    fail();
                }
                break;
            case ExprKind::Binary: {
                bool is_bool_op = (e->op == TokenType::LT || e->op == TokenType::GT ||
                                    e->op == TokenType::LE || e->op == TokenType::GE ||
                                    e->op == TokenType::EQ || e->op == TokenType::NEQ ||
                                    e->op == TokenType::AND || e->op == TokenType::OR);
                bool is_arith_op = (e->op == TokenType::PLUS || e->op == TokenType::MINUS ||
                                     e->op == TokenType::STAR || e->op == TokenType::SLASH ||
                                     e->op == TokenType::PERCENT);
                if (is_bool_op) {
                    bool operand_cond = (e->op == TokenType::AND || e->op == TokenType::OR);
                    scan_expr(e->kids().left, operand_cond);
                    scan_expr(e->kids().right, operand_cond);
                } else if (is_arith_op) {
                    scan_expr(e->kids().left, false);
                    scan_expr(e->kids().right, false);
                } else {
                    fail();
                }
                break;
            }
            case ExprKind::Call: {
                const bool qualified_int = e->kids().callee && e->kids().callee->kind == ExprKind::Member &&
                    e->kids().callee->name == "int" && e->kids().callee->kids().object &&
                    e->kids().callee->kids().object->kind == ExprKind::Ident && e->kids().callee->kids().object->name == "bc";
                if (!e->kids().callee || (e->kids().callee->kind != ExprKind::Ident && !qualified_int)) {
                    if (e->kids().callee && e->kids().callee->kind == ExprKind::Member && math_whitelist().count(e->kids().callee->name)) {
                        fail(("calls " + e->kids().callee->name + " through a module alias while the program also declares its own '" +
                              e->kids().callee->name + "'; native code cannot tell the two apart").c_str());
                    } else if (e->kids().callee && e->kids().callee->kind == ExprKind::Member) {
                        std::string hint = e->kids().callee->name == "len"
                            ? "; pass the length in as a number argument instead"
                            : "";
                        fail(("calls '" + e->kids().callee->name + "' through a module name, and it is not a whitelisted math builtin" + hint).c_str());
                    } else {
                        fail();
                    }
                    return;
                }
                const std::string& name = e->kids().callee->name;
                if (name == kF64Call) {
                    if (e->kids().args.empty() || e->kids().args.size() > 2) { fail("f64_array needs a length and an optional initial value"); return; }
                    for (const auto& arg : e->kids().args) scan_expr(arg, false);
                    return;
                }
                if (name == kHasCall) {
                    if (e->kids().args.size() != 2) { fail("has requires two arguments"); return; }
                    for (const auto& arg : e->kids().args) scan_expr(arg, false);
                    return;
                }
                if (name == kLenCall) {
                    if (!e->aux().native_fallback_func.empty() && e->kids().args.size() == 1 &&
                        e->kids().args[0] && e->kids().args[0]->kind == ExprKind::Ident &&
                        fn_opaque_param(e->kids().args[0]->name)) return;
                    if (e->kids().args.size() != 1 || !e->kids().args[0]) fail("len needs one argument");
                    else scan_expr(e->kids().args[0], false);
                    return;
                }
                auto mit = math_whitelist().find(name);
                if (mit != math_whitelist().end()) {
                    if (mit->second.kind == MathKind::ToInt || mit->second.kind == MathKind::ToBool) {
                        if (e->kids().args.size() > 1) { fail(); return; }
                    } else {
                    size_t want = (mit->second.kind == MathKind::AlwaysFloat1 || mit->second.kind == MathKind::Pred1 || mit->second.kind == MathKind::Integer1) ? 1
                                : mit->second.kind == MathKind::AlwaysFloat2 ? 2
                                : mit->second.kind == MathKind::AlwaysFloat3 ? 3
                                : 2;
                    if (e->kids().args.size() != want) { fail(); return; }
                    }
                } else if (candidates_.count(name)) {
                    calls_.insert(name);
                    const FnInfo& callee = candidates_.at(name);
                    if (e->kids().args.size() != callee.param_names.size()) { fail(); return; }
                    for (size_t i = 0; i < e->kids().args.size(); i++) {
                        if (callee.array_params.count(callee.param_names[i])) {
                            scan_expr(e->kids().args[i], false);
                        } else if (callee.opaque_params.count(callee.param_names[i])) {
                            if (e->kids().args[i]->kind != ExprKind::Ident) { fail(); return; }
                        } else {
                            scan_expr(e->kids().args[i], false);
                        }
                    }
                    return;
                } else {
                    fail(("calls '" + name + "', which is neither a native-eligible function nor a whitelisted math builtin").c_str());
                    return;
                }
                for (const auto& a : e->kids().args) scan_expr(a, name == "bool");
                break;
            }
            case ExprKind::Assign:
            case ExprKind::CompoundAssign:
                fail();
                break;
        }
    }
};

bool always_returns(const std::vector<StmtPtr>& body) {
    for (const auto& s : body) {
        if (!s) continue;
        if (s->kind == StmtKind::Return) return true;
        if (s->kind == StmtKind::If) {
            if (s->aux().else_body.empty()) continue;
            if (!always_returns(s->aux().then_body)) continue;
            bool all_elifs_return = std::all_of(s->aux().elifs.begin(), s->aux().elifs.end(),
                [](const std::pair<ExprPtr, std::vector<StmtPtr>>& el) { return always_returns(el.second); });
            if (all_elifs_return && always_returns(s->aux().else_body)) return true;
        }
    }
    return false;
}



class TypeInferer {
public:
    TypeInferer(InstMap& insts, const InstMap& bases, std::vector<std::string>& order)
        : insts_(insts), bases_(bases), order_(order) {}

    bool overflowed() const { return overflow_; }

    std::string ensure(const std::string& base, const std::string& sig) {
        const std::string key = base + "$" + sig;
        if (insts_.count(key)) return key;
        if (insts_.size() >= kMaxInstances) { overflow_ = true; return ""; }
        FnInfo fn = bases_.at(base);
        fn.bases = &bases_;
        fn.base_name = base;
        fn.sig = sig;
        fn.key = key;
        if (!always_returns(fn.decl->body)) { fn.return_type = NType::None; fn.ret_seen = 16; }
        for (size_t i = 0; i < fn.param_names.size() && i < sig.size(); i++) {
            const std::string& p = fn.param_names[i];
            switch (sig[i]) {
                case 'A': case 'a': fn.local_types[p] = NType::Array; fn.array_params.insert(p); break;
                case 'J': case 'j': fn.local_types[p] = NType::I64Array; fn.array_params.insert(p); break;
                case 's': fn.local_types[p] = NType::StringArray; fn.array_params.insert(p); break;
                case 'b': fn.local_types[p] = NType::BoolArray; fn.array_params.insert(p); break;
                case 'v': case 'w': case 'q': case 'u': case 'x': case 'y':
                    fn.local_types[p] = static_cast<NType>(
                        static_cast<int>(NType::VectorArray) + native_nested_shape(sig[i]));
                    fn.array_params.insert(p);
                    break;
                case 'O': fn.local_types[p] = NType::Opaque; break;
                case 'D': case 'G': case 'T': case 'H': case 'K':
                    fn.local_types[p] = static_cast<NType>(static_cast<int>(NType::DictInt) + dict_signature_hint(sig[i]));
                    fn.seen[p] = 64;
                    break;
                case 'S': fn.local_types[p] = NType::String; fn.seen[p] = 32; break;
                case 'B': fn.local_types[p] = NType::Bool; fn.seen[p] = 4; break;
                case 'I': fn.local_types[p] = NType::Int;   fn.seen[p] = 1; break;
                case 'F': fn.local_types[p] = NType::Float; fn.seen[p] = 2; break;
                default:  fn.local_types[p] = NType::Float; fn.seen[p] = 3; break;
            }
        }
        for (const auto& s : fn.decl->body)
            if (const Expr* allocation = f64_allocation(s)) {
                const std::string& name = allocation->kids().target->name;
                if (std::find(fn.param_names.begin(), fn.param_names.end(), name) == fn.param_names.end())
                    fn.packed_locals.insert(name);
            }
        collect_locals(fn.decl->body, fn.local_types);
        insts_.emplace(key, std::move(fn));
        order_.push_back(key);
        changed_ = true;
        return key;
    }

    void run() {
        for (int iter = 0; iter < 10000; iter++) {
            changed_ = false;
            for (size_t i = 0; i < order_.size(); i++) {
                FnInfo& fn = insts_.at(order_[i]);
                for (const auto& s : fn.decl->body) propagate_stmt(fn, s);
            }
            if (!changed_) break;
        }
    }

private:
    InstMap& insts_;
    const InstMap& bases_;
    std::vector<std::string>& order_;
    bool changed_ = false;
    bool overflow_ = false;

    void collect_locals(const std::vector<StmtPtr>& body, std::unordered_map<std::string, NType>& out) {
        for (const auto& s : body) {
            if (!s) continue;
            switch (s->kind) {
                case StmtKind::VarDecl:
                    if (s->expr && s->expr->kind == ExprKind::Assign && s->expr->kids().target &&
                        s->expr->kids().target->kind == ExprKind::Ident) {
                        out.emplace(s->expr->kids().target->name, NType::Unknown);
                    }
                    break;
                case StmtKind::If:
                    collect_locals(s->aux().then_body, out);
                    for (const auto& el : s->aux().elifs) collect_locals(el.second, out);
                    collect_locals(s->aux().else_body, out);
                    break;
                case StmtKind::While:
                    collect_locals(s->body, out);
                    break;
                case StmtKind::For:
                    out.emplace(s->aux().loop_var, NType::Int);
                    collect_locals(s->body, out);
                    break;
                default:
                    break;
            }
        }
    }

    NType type_of(FnInfo& fn, const ExprPtr& e) { return infer_expr_type(insts_, fn, e); }

    void assign(FnInfo& fn, const std::string& name, NType t, bool certain_float) {
        if (t == NType::Unknown) return;
        auto it = fn.local_types.find(name);
        if (it == fn.local_types.end()) { fn.local_types[name] = t; changed_ = true; it = fn.local_types.find(name); }
        else if (it->second == NType::Unknown ||
                 (is_array_type(t) && is_array_type(it->second) && vector_hint_rank(t) > vector_hint_rank(it->second)) ||
                 (t == NType::Float && (it->second == NType::Int || it->second == NType::Bool)) ||
                 (t == NType::Int && it->second == NType::Bool)) { it->second = t; changed_ = true; }
        const int bits = is_dict_type(t) ? 64 : t == NType::String ? 32 : t == NType::None ? 16 : is_array_type(t) ? 8 : t == NType::Bool ? 4 : t == NType::Int ? 1 : (certain_float ? 2 : 3);
        int& seen = fn.seen[name];
        if ((seen | bits) != seen) { seen |= bits; changed_ = true; }
    }

    void discover(FnInfo& fn, const ExprPtr& e) {
        expr_tree_all(e, [&](const ExprPtr& n) {
            if (n->kind == ExprKind::Call && n->kids().callee && n->kids().callee->kind == ExprKind::Ident &&
                !builtin_call_name(n->kids().callee->name)) {
                std::string key, base, sig;
                if (callee_key(insts_, fn, n, key, &base, &sig)) ensure(base, sig);
            }
            return true;
        });
    }

    void propagate_stmt(FnInfo& fn, const StmtPtr& s) {
        if (!s) return;
        discover(fn, s->expr); discover(fn, s->cond); discover(fn, s->ret_value);
        discover(fn, s->kind == StmtKind::For && s->aux().iterable && !s->aux().iterable->kids().args.empty()
                         ? s->aux().iterable->kids().args[0] : s->aux().iterable);
        for (const auto& el : s->aux().elifs) discover(fn, el.first);
        switch (s->kind) {
            case StmtKind::VarDecl:
                if (s->expr && s->expr->kind == ExprKind::Assign && s->expr->kids().target &&
                    s->expr->kids().target->kind == ExprKind::Ident) {
                    const NType t = type_of(fn, s->expr->kids().value);
                    assign(fn, s->expr->kids().target->name, t, definitely_float(insts_, fn, s->expr->kids().value));
                }
                break;
            case StmtKind::ExprStmt:
                if (is_native_push(s->expr) && s->expr->kids().args.size() == 2) {
                    const auto& target = s->expr->kids().args[0]->name;
                    if (std::find(fn.param_names.begin(), fn.param_names.end(), target) == fn.param_names.end() &&
                        fn.local_types.count(target) && is_array_type(fn.local_types.at(target)) &&
                        type_of(fn, s->expr->kids().args[1]) != NType::Unknown)
                        assign(fn, target, vector_of(type_of(fn, s->expr->kids().args[1])), false);
                }
                if (s->expr && s->expr->kind == ExprKind::CompoundAssign && s->expr->kids().target &&
                    s->expr->kids().target->kind == ExprKind::Ident) {
                    const std::string& name = s->expr->kids().target->name;
                    const NType tx = fn.local_types.count(name) ? fn.local_types[name] : NType::Int;
                    const NType tv = type_of(fn, s->expr->kids().value);
                    const NType t = tx == NType::String && tv == NType::String && s->expr->op == TokenType::PLUS_EQ
                        ? NType::String : (tx == NType::Float || tv == NType::Float) ? NType::Float : NType::Int;
                    const bool x_certain = tx == NType::Float && (fn.seen[name] & 1) == 0;
                    assign(fn, name, t, x_certain || definitely_float(insts_, fn, s->expr->kids().value));
                }
                break;
            case StmtKind::If:
                for (const auto& bs : s->aux().then_body) propagate_stmt(fn, bs);
                for (const auto& el : s->aux().elifs)
                    for (const auto& bs : el.second) propagate_stmt(fn, bs);
                for (const auto& bs : s->aux().else_body) propagate_stmt(fn, bs);
                break;
            case StmtKind::While:
                for (const auto& bs : s->body) propagate_stmt(fn, bs);
                break;
            case StmtKind::For:
                assign(fn, s->aux().loop_var, NType::Int, false);
                for (const auto& bs : s->body) propagate_stmt(fn, bs);
                break;
            case StmtKind::Return:
                {
                    fn.has_return = true;
                    const NType t = s->ret_value ? type_of(fn, s->ret_value) : NType::None;
                    if (t == NType::Unknown) break;
                    if (fn.return_type == NType::Unknown ||
                        (is_array_type(t) && is_array_type(fn.return_type) && vector_hint_rank(t) > vector_hint_rank(fn.return_type)) ||
                        (t == NType::Float && (fn.return_type == NType::Int || fn.return_type == NType::Bool)) ||
                        (t == NType::Int && fn.return_type == NType::Bool)) {
                        fn.return_type = t; changed_ = true;
                    }
                    const int bits = is_dict_type(t) ? 64 : t == NType::String ? 32 : t == NType::None ? 16 : is_array_type(t) ? 8 : t == NType::Bool ? 4 : t == NType::Int ? 1 : (definitely_float(insts_, fn, s->ret_value) ? 2 : 3);
                    if ((fn.ret_seen | bits) != fn.ret_seen) { fn.ret_seen |= bits; changed_ = true; }
                }
                break;
            default:
                break;
        }
    }
};
