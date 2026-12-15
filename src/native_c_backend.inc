// C emission for the native variants selected by the JIT.

class CCodeGen {
public:
    CCodeGen(InstMap& insts, const std::unordered_map<std::string, int>& fallback_indices, bool locations = true)
        : locations_(locations), fns_(insts), fallback_indices_(fallback_indices) {}

    std::vector<NativeSite> site_rows() const {
        std::vector<NativeSite> rows;
        rows.reserve(sites_.size());
        for (const auto& rec : sites_) {
            NativeSite site;
            site.func = rec.func;
            site.file = rec.file;
            site.line = rec.line;
            site.col = rec.col;
            rows.push_back(std::move(site));
        }
        return rows;
    }

    std::string generate(const std::vector<std::string>& emit_order,
                         const std::vector<std::string>& exported) {
        std::ostringstream out;
        out << kPreamble << "\n" << kNativeNumericSource << "\n" << vector_preamble() << "\n";
        for (const auto& key : emit_order) out << signature(fns_.at(key)) << ";\n";
        out << "\n";
        for (const auto& key : emit_order) emit_function(out, fns_.at(key));
        for (const auto& key : exported) emit_entry(out, fns_.at(key));
        out << "typedef struct { const char* name; const char* sig; "
               "void (*entry)(const CsyNativeArg*, int*, int*, CsyRet*); int ret_float; } CsyEntryRow;\n";
        out << "typedef struct { const char* name; const char* sig; int user_nparams; "
               "const char* const* global_names; int global_count; } CsyGlobalRow;\n";
        for (const auto& key : exported) {
            const FnInfo& f = fns_.at(key);
            if (f.global_params.empty()) continue;
            out << "static const char* csy_gnames" << f.id << "[] = {";
            for (size_t i = 0; i < f.global_params.size(); i++) {
                if (i) out << ", ";
                out << "\"" << c_escape(f.global_params[i]) << "\"";
            }
            out << "};\n";
        }
        const bool typed_entries = std::any_of(exported.begin(), exported.end(), [&](const std::string& key) {
            return fns_.at(key).sig.find_first_of(native_nested_signatures + 1) != std::string::npos;
        });
        const bool new_callbacks = std::any_of(emit_order.begin(), emit_order.end(), [&](const std::string& key) {
            return fns_.at(key).buffers_output || needs_opaque_truth(fns_.at(key));
        });
        const bool string_callbacks = std::any_of(emit_order.begin(), emit_order.end(), [&](const std::string& key) {
            return fns_.at(key).uses_strings;
        });
        const bool dict_callbacks = std::any_of(emit_order.begin(), emit_order.end(), [&](const std::string& key) {
            return fns_.at(key).uses_dicts;
        });
        const bool array_callbacks = std::any_of(emit_order.begin(), emit_order.end(), [&](const std::string& key) {
            return !fns_.at(key).packed_locals.empty();
        });
        const char* entry_suffix = array_callbacks ? "_v6" : dict_callbacks ? "_v5" : string_callbacks ? "_v4" : new_callbacks ? "_v3" : typed_entries ? "_v2" : "";
        out << "const CsyEntryRow csy_entry_table" << entry_suffix << "[] = {\n";
        for (const auto& key : exported) {
            const FnInfo& f = fns_.at(key);
            out << "  {\"" << c_escape(f.base_name) << "\", \"" << f.sig << "\", csy_entry" << f.id << ", "
                << (is_dict_type(f.return_type) ? 6 : f.return_type == NType::String ? 5 : f.return_type == NType::None ? 4 : is_array_type(f.return_type) ? 3 : f.return_type == NType::Float ? 1 : (f.return_type == NType::Bool ? 2 : 0)) << "},\n";
        }
        out << "  {0, 0, 0, 0}\n};\n";
        out << "const int csy_entry_count" << entry_suffix << " = " << exported.size() << ";\n";
        out << "const CsyGlobalRow csy_global_table[] = {\n";
        for (const auto& key : exported) {
            const FnInfo& f = fns_.at(key);
            out << "  {\"" << c_escape(f.base_name) << "\", \"" << f.sig << "\", " << f.user_param_count << ", "
                << (f.global_params.empty() ? "0" : "csy_gnames" + std::to_string(f.id)) << ", "
                << f.global_params.size() << "},\n";
        }
        out << "  {0, 0, 0, 0, 0}\n};\n";
        out << "const int csy_global_count = " << exported.size() << ";\n";
        out << "typedef struct { const char* func; const char* file; int line; int col; } CsySiteRow;\n";
        out << "const CsySiteRow csy_site_table[] = {\n";
        for (const auto& rec : sites_) {
            if (locations_) {
                out << "  {\"" << c_escape(rec.func) << "\", \"" << c_escape(rec.file) << "\", "
                    << rec.line << ", " << rec.col << "},\n";
            } else {
                out << "  {\"" << c_escape(rec.func) << "\", 0, 0, 0},\n";
            }
        }
        out << "  {0, 0, 0, 0}\n};\n";
        out << "const int csy_site_count = " << sites_.size() << ";\n";
        return out.str();
    }

private:
    bool locations_ = true;
    InstMap& fns_;
    const std::unordered_map<std::string, int>& fallback_indices_;
    size_t temp_id_ = 0;
    std::unordered_map<const Expr*, size_t> call_tag_ids_;
    struct SiteRec { std::string func, file; int line = 0, col = 0; };
    std::vector<SiteRec> sites_;

    std::string site_id(const FnInfo& fn, const NodeTok& tok) {
        if (sites_.size() >= (1u << 22)) return "0";
        SiteRec rec;
        rec.func = fn.base_name;
        if (tok.file_ptr) rec.file = *tok.file_ptr;
        rec.line = tok.line;
        rec.col = tok.col;
        sites_.push_back(std::move(rec));
        return std::to_string(sites_.size());
    }

    bool has_dynamic_tag(const FnInfo& fn, const std::string& name) const {
        auto it = fn.seen.find(name);
        return it != fn.seen.end() && (it->second & 3) == 3;
    }
    std::string tag_name(const std::string& name) const { return "tag_" + vname(name); }
    std::string call_tag_name(const ExprPtr& e) {
        auto it = call_tag_ids_.find(e.get());
        if (it == call_tag_ids_.end()) it = call_tag_ids_.emplace(e.get(), temp_id_++).first;
        return "__csy_call_tag_" + std::to_string(it->second);
    }

    static std::string c_escape(const std::string& s) {
        std::string r;
        for (char c : s) { if (c == '"' || c == '\\') r += '\\'; r += c; }
        return r;
    }
    static std::string c_type(NType t) {
        return is_array_type(t) ? "CsyVec*" : t == NType::Float ? "double" : (t == NType::Opaque || t == NType::String || is_dict_type(t)) ? "const void*" : "long long";
    }
    static std::string vname(const std::string& n) {
        if (!n.empty() && n[0] == '$') return "__" + n.substr(1);
        return "v_" + n;
    }
    static std::string fname(const FnInfo& f) { return "csy_fn" + std::to_string(f.id); }

    std::string signature(const FnInfo& fn) {
        std::ostringstream s;
        s << "static " << c_type(fn.return_type) << " " << fname(fn) << "(";
        for (size_t i = 0; i < fn.param_names.size(); i++) {
            const std::string& p = fn.param_names[i];
            switch (fn.sig[i]) {
                case 'A': s << "double* p_" << p << ", long long plen_" << p << ", "; break;
                case 'J': s << "long long* p_" << p << ", long long plen_" << p << ", "; break;
                case 'a': case 'j': case 'b': case 'v': case 'w': case 'q': case 'u': case 'x': case 'y': case 's': s << "CsyVec* p_" << p << ", long long plen_" << p << ", "; break;
                case 'D': case 'G': case 'T': case 'H': case 'K': case 'S': case 'O': s << "const void* p_" << p << ", "; break;
                case 'B': case 'I': s << "long long p_" << p << ", "; break;
                case 'M': s << "double p_" << p << ", int p_tag_" << p << ", "; break;
                default:  s << "double p_" << p << ", "; break;
            }
        }
        s << "void* __ctx, CsyNativeFallback __fallback, int __depth, int* __err";
        if (returns_maybe_int(fn)) s << ", int* __rtag";
        s << ")";
        return s.str();
    }

    void emit_entry(std::ostringstream& out, const FnInfo& fn) {
        out << "static void csy_entry" << fn.id << "(const CsyNativeArg* a, int* err, int* rtag, CsyRet* out) {\n";
        out << "  void* ctx = " << "a[0].context" << ";\n";
        out << "  CsyNativeFallback fallback = " << "a[0].fallback" << ";\n";
        for (size_t gi : entry_guard_params(fn))
            out << "  if (a[" << gi << "].ival >= 9007199254740992LL || a[" << gi << "].ival <= -9007199254740992LL) { *err = 5; return; }\n";
        out << "  " << c_type(fn.return_type) << " r = " << fname(fn) << "(";
        for (size_t i = 0; i < fn.param_names.size(); i++) {
            switch (fn.sig[i]) {
                case 'A': out << "a[" << i << "].data, a[" << i << "].length, "; break;
                case 'J': out << "a[" << i << "].idata, a[" << i << "].length, "; break;
                case 'a': case 'j': case 'b': case 'v': case 'w': case 'q': case 'u': case 'x': case 'y': case 's': out << "(CsyVec*)a[" << i << "].opaque, a[" << i << "].length, "; break;
                case 'D': case 'G': case 'T': case 'H': case 'K': case 'S': case 'O': out << "a[" << i << "].opaque, "; break;
                case 'B': case 'I': out << "a[" << i << "].ival, "; break;
                default:  out << "a[" << i << "].number, "; break;
            }
        }
        out << "ctx, fallback, 0, err" << (returns_maybe_int(fn) ? ", rtag" : "") << ");\n";
        if (fn.return_type == NType::Float && !returns_maybe_int(fn)) out << "  if (!*err) *rtag = 1;\n";
        out << ((boxed_dict_payload(fn.return_type)) ? "  out->i = (long long)(intptr_t)r;\n" : fn.return_type == NType::Float ? "  out->f = r;\n" : "  out->i = r;\n");
        out << "}\n\n";
    }

    void emit_function(std::ostringstream& out, FnInfo& fn) {
        call_tag_ids_.clear();
        out << signature(fn) << " {\n";
        out << "  if (__depth >= CSY_MAX_NATIVE_DEPTH) { *__err = 2; return 0; }\n";
        all_stmt_exprs(fn.decl->body, [&](const ExprPtr& e) {
            expr_tree_all(e, [&](const ExprPtr& node) {
                if (node && node->kind == ExprKind::Call && node->kids().callee && node->kids().callee->kind == ExprKind::Ident &&
                    !builtin_call_name(node->kids().callee->name)) {
                    std::string key;
                    if (callee_key(fns_, fn, node, key) && returns_maybe_int(fns_.at(key))) call_tag_name(node);
                }
                return true;
            });
            return true;
        });
        for (const auto& [node, id] : call_tag_ids_) {
            (void)node;
            out << "  int __csy_call_tag_" << id << " = 0;\n";
        }
        for (size_t i = 0; i < fn.param_names.size(); i++) {
            const std::string& p = fn.param_names[i];
            const NType t = fn.local_types.at(p);
            if (is_array_type(t)) {
                out << "  " << (is_tagged_sig_char(fn.sig[i]) ? "CsyVec*" : t == NType::Array ? "double*" : "long long*") << " "
                    << vname(p) << " = p_" << p << ";\n";
                out << "  long long len_" << p << " = plen_" << p << ";\n";
            } else if (t == NType::Opaque || t == NType::String || is_dict_type(t)) {
                out << "  const void* " << vname(p) << " = p_" << p << ";\n";
            } else {
                out << "  " << c_type(t) << " " << vname(p) << " = (" << c_type(t) << ")p_" << p << ";\n";
                if (has_dynamic_tag(fn, p)) {
                    out << "  int " << tag_name(p) << " = "
                        << (fn.sig[i] == 'M' ? "p_tag_" + p : (fn.sig[i] == 'F' ? "1" : "0")) << ";\n";
                }
            }
        }
        for (const auto& [local, t] : fn.local_types) {
            if (std::find(fn.param_names.begin(), fn.param_names.end(), local) != fn.param_names.end()) continue;
            out << "  " << (fn.packed_locals.count(local) ? "double*" : c_type(t)) << " " << vname(local) << " = 0;\n";
            if (is_array_type(t)) out << "  long long len_" << local << " = 0;\n";
            if (has_dynamic_tag(fn, local)) out << "  int " << tag_name(local) << " = 0;\n";
        }
        for (const auto& s : fn.decl->body) emit_stmt(out, fn, s, 1);
        out << "  return 0;\n";
        out << "}\n\n";
    }

    void indent(std::ostringstream& out, int n) { for (int i = 0; i < n; i++) out << "  "; }

    std::string truthy(FnInfo& fn, const ExprPtr& e) {
        const auto type = infer_expr_type(fns_, fn, e);
        if (type == NType::Opaque || type == NType::String || is_dict_type(type))
            return "({ const void* value = " + expr(fn, e) +
                   "; if (*__err) return 0; __fallback(__ctx, -13, value, __err) != 0; })";
        if (is_array_type(type)) {
            if (e->kind == ExprKind::Ident && !param_is_tagged(fn, e->name))
                return "(len_" + e->name + " != 0)";
            const std::string view = "__truth_view_" + std::to_string(temp_id_++);
            return "({ CsyVec* " + view + " = " + expr(fn, e) +
                   "; if (*__err) return 0; " + view + "->length != 0; })";
        }
        return "((" + expr(fn, e) + ") != 0)";
    }

    static bool can_fail(const std::string& code) { return code.find("__err") != std::string::npos; }

    std::unordered_set<const Expr*> fast_index_;

    struct LoopScan {
        std::set<std::string> assigned;
        std::vector<const Expr*> indexed;
        bool ok = true;
    };

    struct Affine { bool ok = false; bool dep = false; };

    void scan_loop_body(const std::vector<StmtPtr>& body, LoopScan& scan) {
        auto collect = [&](const ExprPtr& e) {
            expr_tree_all(e, [&](const ExprPtr& n) {
                if (n && n->kind == ExprKind::Index) scan.indexed.push_back(n.get());
                return true;
            });
        };
        for (const auto& st : body) {
            if (!st) continue;
            switch (st->kind) {
                case StmtKind::VarDecl:
                case StmtKind::ExprStmt: {
                    if (!st->expr) { scan.ok = false; break; }
                    const auto& t = st->expr->kids().target;
                    if (t && t->kind == ExprKind::Ident) scan.assigned.insert(t->name);
                    collect(st->expr);
                    break;
                }
                case StmtKind::If:
                    collect(st->cond);
                    scan_loop_body(st->aux().then_body, scan);
                    for (const auto& el : st->aux().elifs) { collect(el.first); scan_loop_body(el.second, scan); }
                    scan_loop_body(st->aux().else_body, scan);
                    break;
                case StmtKind::Return:
                    collect(st->ret_value);
                    break;
                case StmtKind::Break:
                case StmtKind::Continue:
                    break;
                default:
                    scan.ok = false;
                    break;
            }
        }
    }

    Affine affine_of(FnInfo& fn, const ExprPtr& e, const std::string& lv, const std::set<std::string>& assigned) {
        Affine r;
        if (!e || infer_expr_type(fns_, fn, e) != NType::Int) return r;
        switch (e->kind) {
            case ExprKind::Int:
                r.ok = true;
                return r;
            case ExprKind::Ident:
                if (e->name == lv) { r.ok = true; r.dep = true; return r; }
                if (assigned.count(e->name)) return r;
                r.ok = true;
                return r;
            case ExprKind::Unary: {
                if (e->op != TokenType::MINUS) return r;
                return affine_of(fn, e->kids().operand, lv, assigned);
            }
            case ExprKind::Binary: {
                if (e->op != TokenType::PLUS && e->op != TokenType::MINUS && e->op != TokenType::STAR) return r;
                const Affine l = affine_of(fn, e->kids().left, lv, assigned);
                const Affine rr = affine_of(fn, e->kids().right, lv, assigned);
                if (!l.ok || !rr.ok) return r;
                if (e->op == TokenType::STAR && l.dep && rr.dep) return r;
                r.ok = true;
                r.dep = l.dep || rr.dep;
                return r;
            }
            default:
                return r;
        }
    }

    std::string plain_index(const ExprPtr& e) {
        switch (e->kind) {
            case ExprKind::None: return "0LL";
            case ExprKind::Int: return std::to_string(e->int_val) + "LL";
            case ExprKind::Ident: return vname(e->name);
            case ExprKind::Unary: return "(-(" + plain_index(e->kids().operand) + "))";
            default: {
                const char* op = e->op == TokenType::PLUS ? "+" : e->op == TokenType::MINUS ? "-" : "*";
                return "(" + plain_index(e->kids().left) + " " + op + " " + plain_index(e->kids().right) + ")";
            }
        }
    }

    std::string checked_eval(const ExprPtr& e, const std::string& lv, const std::string& ctr_value,
                             const std::string& ok, std::ostringstream& pre, size_t& tmp_id) {
        switch (e->kind) {
            case ExprKind::None: return "0LL";
            case ExprKind::Int: return std::to_string(e->int_val) + "LL";
            case ExprKind::Ident: return e->name == lv ? ctr_value : vname(e->name);
            case ExprKind::Unary: {
                const std::string x = checked_eval(e->kids().operand, lv, ctr_value, ok, pre, tmp_id);
                const std::string t = "__vt" + std::to_string(tmp_id++);
                pre << "long long " << t << "; " << ok << " &= !__builtin_sub_overflow(0LL, " << x << ", &" << t << ");\n";
                return t;
            }
            default: {
                const std::string l = checked_eval(e->kids().left, lv, ctr_value, ok, pre, tmp_id);
                const std::string r = checked_eval(e->kids().right, lv, ctr_value, ok, pre, tmp_id);
                const char* fn_name = e->op == TokenType::PLUS ? "__builtin_add_overflow" :
                                      e->op == TokenType::MINUS ? "__builtin_sub_overflow" : "__builtin_mul_overflow";
                const std::string t = "__vt" + std::to_string(tmp_id++);
                pre << "long long " << t << "; " << ok << " &= !" << fn_name << "(" << l << ", " << r << ", &" << t << ");\n";
                return t;
            }
        }
    }

    bool plan_versioned_loop(FnInfo& fn, const StmtPtr& s, const std::string& bound, size_t id,
                             std::string& preheader, std::string& ok_name) {
        const std::string lv_name = s->aux().loop_var;
        LoopScan scan;
        scan_loop_body(s->body, scan);
        if (!scan.ok || scan.assigned.count(lv_name)) return false;
        struct Access { const Expr* node; std::string array; std::string plain; };
        std::vector<Access> accesses;
        std::set<const Expr*> seen_nodes;
        for (const Expr* idx : scan.indexed) {
            if (!seen_nodes.insert(idx).second) continue;
            const auto& obj = idx->kids().object;
            if (!obj || obj->kind != ExprKind::Ident || scan.assigned.count(obj->name)) continue;
            if (!is_array_type(infer_expr_type(fns_, fn, obj))) continue;
            if (param_is_tagged(fn, obj->name)) continue;
            if (!affine_of(fn, idx->kids().index, lv_name, scan.assigned).ok) continue;
            accesses.push_back({idx, obj->name, plain_index(idx->kids().index)});
        }
        if (accesses.empty()) return false;
        ok_name = "__vok" + std::to_string(id);
        std::ostringstream pre;
        pre << "int " << ok_name << " = (*__err == 0);\n";
        pre << "if (" << bound << " > 0) {\n";
        size_t tmp_id = 0;
        std::set<std::string> done;
        const std::string last = "(" + bound + " - 1)";
        for (const auto& a : accesses) {
            const std::string key = a.array + "|" + a.plain;
            if (!done.insert(key).second) continue;
            const ExprPtr index_expr = a.node->kids().index;
            const std::string first_v = checked_eval(index_expr, lv_name, "0LL", ok_name, pre, tmp_id);
            const std::string last_v = checked_eval(index_expr, lv_name, last, ok_name, pre, tmp_id);
            pre << ok_name << " &= (" << first_v << " >= 0) & (" << first_v << " < len_" << a.array << ") & ("
                << last_v << " >= 0) & (" << last_v << " < len_" << a.array << ");\n";
        }
        pre << "}\n";
        preheader = pre.str();
        for (const auto& a : accesses) fast_index_.insert(a.node);
        return true;
    }

    std::string fast_set_text(FnInfo& fn, const ExprPtr& target, const std::string& value_text, int op_kind) {
        const bool int_array = infer_expr_type(fns_, fn, target->kids().object) == NType::I64Array;
        const std::string elem = vname(target->kids().object->name) + "[" + plain_index(target->kids().index) + "]";
        const char* assign = op_kind == 0 ? " = " : op_kind == 1 ? " += " : " -= ";
        const std::string type = int_array ? "long long" : "double";
        if (can_fail(value_text))
            return "{ " + type + " __fv = (" + value_text + "); if (!*__err) " + elem + assign + "__fv; }\n";
        return elem + assign + "(" + value_text + ");\n";
    }

    // Hold the receiver across index and RHS evaluation. The view remains
    // valid if either expression replaces its parent slot or grows its data.
    void stage_index_receiver(std::ostream& out, FnInfo& fn, const ExprPtr& receiver,
                              std::string& array, std::string& length) {
        if (receiver->kind == ExprKind::Ident) {
            array = vname(receiver->name);
            length = "len_" + receiver->name;
        } else {
            array = "__receiver_" + std::to_string(temp_id_++);
            length = "0"; // Tagged access always reads the current view length.
            out << "CsyVec* " << array << " = " << expr(fn, receiver) << "; if (*__err) return 0; ";
        }
    }

    std::string array_set_text(FnInfo& fn, const ExprPtr& target, const ExprPtr& value) {
        const auto& receiver = target->kids().object;
        const bool integer = infer_expr_type(fns_, fn, receiver) == NType::I64Array;
        const auto value_type = infer_expr_type(fns_, fn, value);
        const bool tagged = indexed_view(fn, receiver);
        std::ostringstream out;
        out << "{ ";
        std::string array, length;
        stage_index_receiver(out, fn, receiver, array, length);
        if ((value_type == NType::Bool || is_array_type(value_type) || value_type == NType::String) && tagged) {
            out << "struct { CsyVec* view; long long index; long long value; } capture; "
                << "capture.view = " << array << "; capture.index = " << expr(fn, target->kids().index)
                << "; if (*__err) return 0; capture.value = "
                << ((is_array_type(value_type) || value_type == NType::String) ? "(long long)(intptr_t)(" + expr(fn, value) + ")" : expr(fn, value))
                << "; if (*__err) return 0; __fallback(__ctx, " << (value_type == NType::Bool ? "-11" : value_type == NType::String ? "-23" : "-12")
                << ", &capture, __err); if (*__err) return 0; }\n";
            return out.str();
        }
        out << "long long __idx = (long long)(" << expr(fn, target->kids().index)
            << "); if (*__err) return 0; " << (integer ? "long long" : "double")
            << " __next = " << expr(fn, value) << "; if (*__err) return 0; "
            << (tagged ? (integer ? "csy_tv_set_i(" : "csy_tv_set_f(")
                       : (integer ? "csy_i64_array_set(" : "csy_array_set(")) << array
            << ", " << length << ", __idx, __next, "
            << (tagged ? "__ctx, __fallback, __err" : "__err, " + site_id(fn, target->tok))
            << "); }\n";
        return out.str();
    }


    std::string dict_payload_text(FnInfo& fn, const std::string& field, const ExprPtr& value) {
        const auto type = infer_expr_type(fns_, fn, value);
        std::string evaluated = expr(fn, value);
        if (boxed_dict_payload(type)) evaluated = "(long long)(intptr_t)(" + evaluated + ")";
        return field + (type == NType::Float ? ".f = " : ".i = ") + evaluated + "; if (*__err) return 0; ";
    }

    std::string dict_set_text(FnInfo& fn, const std::string& receiver, const ExprPtr& key,
                              const ExprPtr& value, int compound = 0, NType old_type = NType::Unknown) {
        const auto rhs_kind = static_cast<long long>(dict_payload_kind(infer_expr_type(fns_, fn, value)));
        std::ostringstream out;
        out << "{ CsyDictUpdate capture = {0}; capture.target.dict = " << receiver
            << "; if (*__err) return 0; capture.target.key = " << expr(fn, key) << "; if (*__err) return 0; ";
        if (compound) {
            out << "capture.target.kind = " << static_cast<long long>(dict_payload_kind(old_type)) << "; "
                << "capture.target.value.i = __fallback(__ctx, -25, &capture.target, __err); if (*__err) return 0; "
                << "capture.operation = " << compound << "; capture.rhs_kind = " << rhs_kind << "; "
                << dict_payload_text(fn, "capture.rhs", value)
                << "__fallback(__ctx, -29, &capture, __err); ";
        } else {
            out << "capture.target.kind = " << rhs_kind << "; "
                << dict_payload_text(fn, "capture.target.value", value)
                << "__fallback(__ctx, -26, &capture.target, __err); ";
        }
        out << "if (*__err) return 0; }";
        return out.str();
    }

    std::string dict_get_text(FnInfo& fn, const ExprPtr& receiver, const ExprPtr& key, NType type, int operation = -25) {
        const std::string result = type == NType::Float ? "result.f" :
            boxed_dict_payload(type) ? "(const void*)(intptr_t)result.i" : "result.i";
        return "({ CsyDictCapture capture = {0}; capture.dict = " + expr(fn, receiver) +
            "; if (*__err) return 0; capture.key = " + expr(fn, key) +
            "; if (*__err) return 0; capture.kind = " + std::to_string(static_cast<long long>(dict_payload_kind(type))) +
            "; CsyRet result; result.i = __fallback(__ctx, " + std::to_string(operation) +
            ", &capture, __err); if (*__err) return 0; " + result + "; })";
    }

    void emit_checked(std::ostringstream& out, const std::string& text, int depth) {
        out << text;
        if (can_fail(text)) { indent(out, depth); out << "if (*__err) return 0;\n"; }
    }

    void emit_output(std::ostringstream& out, FnInfo& fn, const ExprPtr& call, int depth) {
        const auto& args = call->kids().args;
        for (size_t i = 0; i < args.size(); ++i) {
            const auto& value = args[i];
            const int kind = output_payload_kind(fns_, fn, value);
            indent(out, depth);
            out << "{ struct { long long kind; CsyRet payload; long long length, newline; } capture = {0}; "
                << "capture.kind = " << kind << "; capture.newline = " << (i + 1 == args.size()) << "; ";
            if (kind == -7) {
                out << "capture.payload.i = (long long)(intptr_t)" << string_literal(value->str_val)
                    << "; capture.length = " << value->str_val.size();
            } else {
                out << (kind == -3 ? "capture.payload.f = " : "capture.payload.i = ");
                if (kind == -6 || kind == -21) out << "(long long)(intptr_t)";
                out << "(" << expr(fn, value) << ")";
            }
            out << "; if (*__err) return 0; __fallback(__ctx, -14, &capture, __err); if (*__err) return 0; }\n";
        }
    }

    void emit_stmt(std::ostringstream& out, FnInfo& fn, const StmtPtr& s, int depth) {
        if (!s) return;
        switch (s->kind) {
            case StmtKind::VarDecl: {
                std::ostringstream body;
                indent(body, depth);
                if (f64_allocation(s)) {
                    const std::string& name = s->expr->kids().target->name;
                    const auto& args = s->expr->kids().value->kids().args;
                    body << "{ struct { long long length; double initial; } __a; __a.length = (long long)("
                         << expr(fn, args[0]) << "); if (*__err) return 0; __a.initial = (double)("
                         << (args.size() == 2 ? expr(fn, args[1]) : std::string("0"))
                         << "); if (*__err) return 0; long long __data = __fallback(__ctx, -30, &__a, __err); "
                         << "if (*__err) return 0; " << vname(name) << " = (double*)(intptr_t)__data; len_" << name
                         << " = __a.length; }\n";
                } else if (s->expr->kids().target->kind == ExprKind::Index && fast_index_.count(s->expr->kids().target.get())) {
                    body << fast_set_text(fn, s->expr->kids().target, expr(fn, s->expr->kids().value), 0);
                } else if (s->expr->kids().target->kind == ExprKind::Index) {
                    const auto& target = s->expr->kids().target;
                    if (is_dict_type(infer_expr_type(fns_, fn, target->kids().object)))
                        body << dict_set_text(fn, expr(fn, target->kids().object), target->kids().index, s->expr->kids().value) << "\n";
                    else body << array_set_text(fn, target, s->expr->kids().value);
                } else {
                    const std::string& target = s->expr->kids().target->name;
                    body << vname(target) << " = " << expr(fn, s->expr->kids().value) << ";\n";
                    if (has_dynamic_tag(fn, target))
                        body << "  " << tag_name(target) << " = " << tag_expr(fn, s->expr->kids().value) << ";\n";
                }
                emit_checked(out, body.str(), depth);
                break;
            }
            case StmtKind::ExprStmt: {
                if (is_native_output(s->expr)) {
                    emit_output(out, fn, s->expr, depth);
                    break;
                }
                if (is_native_push(s->expr)) {
                    const auto& args = s->expr->kids().args;
                    indent(out, depth);
                    out << vector_push_text(fn, vname(args[0]->name) +
                        (param_is_tagged(fn, args[0]->name) ? "->owner" : ""), args[1]) << "\n";
                    break;
                }
                if (s->expr->kind == ExprKind::Call) {
                    indent(out, depth);
                    emit_checked(out, "(void)(" + expr(fn, s->expr) + ");\n", depth);
                    break;
                }
                std::ostringstream body;
                indent(body, depth);
                if (s->expr->kids().target->kind == ExprKind::Index &&
                    is_dict_type(infer_expr_type(fns_, fn, s->expr->kids().target->kids().object))) {
                    const auto& target = s->expr->kids().target;
                    const int compound = s->expr->kind == ExprKind::Assign ? 0 : compound_operation(s->expr->op);
                    body << dict_set_text(fn, expr(fn, target->kids().object), target->kids().index,
                                          s->expr->kids().value, compound, infer_expr_type(fns_, fn, target)) << "\n";
                } else if (s->expr->kind == ExprKind::Assign && fast_index_.count(s->expr->kids().target.get())) {
                    body << fast_set_text(fn, s->expr->kids().target, expr(fn, s->expr->kids().value), 0);
                } else if (s->expr->kind != ExprKind::Assign && s->expr->kids().target->kind == ExprKind::Index &&
                           (s->expr->op == TokenType::PLUS_EQ || s->expr->op == TokenType::MINUS_EQ) &&
                           fast_index_.count(s->expr->kids().target.get()) &&
                           infer_expr_type(fns_, fn, s->expr->kids().target->kids().object) == NType::Array) {
                    body << fast_set_text(fn, s->expr->kids().target, expr(fn, s->expr->kids().value),
                                          s->expr->op == TokenType::MINUS_EQ ? 2 : 1);
                } else if (s->expr->kind == ExprKind::Assign) {
                    const auto& target = s->expr->kids().target;
                    body << array_set_text(fn, target, s->expr->kids().value);
                } else if (s->expr->kids().target->kind == ExprKind::Index) {
                    const auto& target = s->expr->kids().target;
                    const bool int_array = infer_expr_type(fns_, fn, target->kids().object) == NType::I64Array;
                    std::string array, length;
                    body << "{ ";
                    stage_index_receiver(body, fn, target->kids().object, array, length);
                    const std::string site = site_id(fn, s->expr->tok);
                    const bool tagged = indexed_view(fn, target->kids().object);
                    const char* type = int_array ? "long long" : "double";
                    body << "long long __idx = (long long)(" << expr(fn, target->kids().index)
                         << "); if (*__err) return 0; " << type << " __old = "
                         << (tagged ? (int_array ? "csy_tv_get_i(" : "csy_tv_get_f(")
                                    : (int_array ? "csy_i64_array_get(" : "csy_array_get("))
                         << array << ", " << length << ", __idx, __err"
                         << (tagged ? "" : ", " + site)
                         << "); if (*__err) return 0; " << type << " __rhs = "
                         << expr(fn, s->expr->kids().value) << "; if (*__err) return 0; "
                         << type << " __next = ";
                    const TokenType op = s->expr->op == TokenType::SLASH_EQ ? TokenType::SLASH :
                                         s->expr->op == TokenType::PERCENT_EQ ? TokenType::PERCENT :
                                         s->expr->op == TokenType::STAR_EQ ? TokenType::STAR :
                                         s->expr->op == TokenType::MINUS_EQ ? TokenType::MINUS : TokenType::PLUS;
                    if (int_array) body << safe_integer_arithmetic(op, "__old", "__rhs", site);
                    else if (op == TokenType::SLASH || op == TokenType::PERCENT)
                        body << (op == TokenType::SLASH ? "csy_safe_div_f" : "csy_safe_mod_f")
                             << "(__old, __rhs, __err, " << site << ")";
                    else body << "__old " << (op == TokenType::STAR ? "*" : op == TokenType::MINUS ? "-" : "+") << " __rhs";
                    body << "; if (*__err) return 0; "
                         << (tagged ? (int_array ? "csy_tv_set_i(" : "csy_tv_set_f(")
                                    : (int_array ? "csy_i64_array_set(" : "csy_array_set("))
                         << array << ", " << length << ", __idx, __next, "
                         << (tagged ? "__ctx, __fallback, __err" : "__err, " + site) << "); }\n";
                } else {
                    const std::string target = vname(s->expr->kids().target->name);
                    const TokenType op = s->expr->op == TokenType::PLUS_EQ ? TokenType::PLUS :
                                         s->expr->op == TokenType::MINUS_EQ ? TokenType::MINUS : TokenType::STAR;
                    if (infer_expr_type(fns_, fn, s->expr->kids().target) == NType::String) {
                        body << target << " = (const void*)(intptr_t)"
                             << string_pair(fn, -17, s->expr->kids().target, s->expr->kids().value) << ";\n";
                    } else if (infer_expr_type(fns_, fn, s->expr->kids().target) == NType::Int) {
                        body << target << " = " << safe_integer_arithmetic(op, target, expr(fn, s->expr->kids().value), site_id(fn, s->expr->tok)) << ";\n";
                    } else {
                        body << target << (op == TokenType::PLUS ? " += " : op == TokenType::MINUS ? " -= " : " *= ")
                            << expr(fn, s->expr->kids().value) << ";\n";
                    }
                    if (has_dynamic_tag(fn, s->expr->kids().target->name)) {
                        auto result = std::make_shared<Expr>();
                        result->kind = ExprKind::Binary;
                        result->op = op;
                        result->kids_mut().left = s->expr->kids_mut().target;
                        result->kids_mut().right = s->expr->kids_mut().value;
                        body << "  " << tag_name(s->expr->kids().target->name) << " = " << tag_expr(fn, result) << ";\n";
                    }
                }
                emit_checked(out, body.str(), depth);
                break;
            }
            case StmtKind::If: {
                const std::string cond = "__csy_cond_" + std::to_string(temp_id_++);
                const std::string cond_expr = truthy(fn, s->cond);
                indent(out, depth);
                out << "{ int " << cond << " = " << cond_expr << ";\n";
                if (can_fail(cond_expr)) { indent(out, depth + 1); out << "if (*__err) return 0;\n"; }
                indent(out, depth + 1); out << "if (" << cond << ") {\n";
                for (const auto& bs : s->aux().then_body) emit_stmt(out, fn, bs, depth + 1);
                indent(out, depth + 1); out << "}";
                for (const auto& el : s->aux().elifs) {
                    const std::string elif_cond = "__csy_cond_" + std::to_string(temp_id_++);
                    const std::string elif_expr = truthy(fn, el.first);
                    out << " else { int " << elif_cond << " = " << elif_expr << ";\n";
                    if (can_fail(elif_expr)) { indent(out, depth + 2); out << "if (*__err) return 0;\n"; }
                    indent(out, depth + 2); out << "if (" << elif_cond << ") {\n";
                    for (const auto& bs : el.second) emit_stmt(out, fn, bs, depth + 1);
                    indent(out, depth + 2); out << "}";
                }
                if (!s->aux().else_body.empty()) {
                    out << " else {\n";
                    for (const auto& bs : s->aux().else_body) emit_stmt(out, fn, bs, depth + 1);
                    indent(out, depth + 2); out << "}";
                }
                for (size_t i = 0; i < s->aux().elifs.size(); i++) out << " }";
                out << " }\n";
                break;
            }
            case StmtKind::While: {
                const size_t id = temp_id_++;
                indent(out, depth); out << "while (1) {\n";
                const std::string while_expr = truthy(fn, s->cond);
                indent(out, depth + 1);
                out << "int __csy_cond_" << id << " = " << while_expr << ";\n";
                if (can_fail(while_expr)) { indent(out, depth + 1); out << "if (*__err) return 0;\n"; }
                indent(out, depth + 1); out << "if (!__csy_cond_" << id << ") break;\n";
                for (const auto& bs : s->body) emit_stmt(out, fn, bs, depth + 1);
                indent(out, depth); out << "}\n";
                break;
            }
            case StmtKind::For: {
                const std::string lv = vname(s->aux().loop_var);
                const size_t id = temp_id_++;
                const std::string bound = "__csy_bound_" + std::to_string(id);
                const std::string ctr = "__csy_ctr_" + std::to_string(id);
                const NType bt = infer_expr_type(fns_, fn, s->aux().iterable->kids().args[0]);
                const std::string bound_expr = bt == NType::Float ? "csy_bound_f(" + expr(fn, s->aux().iterable->kids().args[0]) + ")"
                                                                  : "(" + expr(fn, s->aux().iterable->kids().args[0]) + ")";
                indent(out, depth);
                out << "{ long long " << bound << " = " << bound_expr << ";\n";
                if (can_fail(bound_expr)) { indent(out, depth + 1); out << "if (*__err) return 0;\n"; }
                std::string preheader, ok_name;
                const bool versioned = fast_index_.empty() && plan_versioned_loop(fn, s, bound, id, preheader, ok_name);
                auto emit_loop = [&](int level) {
                    indent(out, level);
                    out << "for (long long " << ctr << " = 0; " << ctr << " < " << bound << "; " << ctr << "++) {\n";
                    indent(out, level + 1); out << lv << " = " << ctr << ";\n";
                    for (const auto& bs : s->body) emit_stmt(out, fn, bs, level + 1);
                    indent(out, level); out << "}\n";
                };
                if (versioned) {
                    out << preheader;
                    indent(out, depth + 1); out << "if (" << ok_name << ") {\n";
                    emit_loop(depth + 2);
                    fast_index_.clear();
                    indent(out, depth + 1); out << "} else {\n";
                    emit_loop(depth + 2);
                    indent(out, depth + 1); out << "}\n";
                } else {
                    emit_loop(depth + 1);
                }
                indent(out, depth); out << "}\n";
                break;
            }
            case StmtKind::Return: {
                std::string ret_expr = expr(fn, s->ret_value);
                if (s->ret_value && s->ret_value->kind == ExprKind::Ident && fn.packed_locals.count(s->ret_value->name))
                    ret_expr = "(void*)" + ret_expr;
                indent(out, depth);
                out << "{ " << c_type(fn.return_type) << " __r = (" << c_type(fn.return_type) << ")("
                    << ret_expr << "); " << (can_fail(ret_expr) ? "if (*__err) return 0; " : "");
                if (returns_maybe_int(fn)) out << "*__rtag = " << tag_expr(fn, s->ret_value) << "; ";
                out << "return __r; }\n";
                break;
            }
            case StmtKind::Break:
                indent(out, depth); out << "break;\n";
                break;
            case StmtKind::Continue:
                indent(out, depth); out << "continue;\n";
                break;
            default:
                break;
        }
    }

    // C leaves operand/argument evaluation order unspecified; CSy evaluates left to right.
    std::string ordered_values(const std::vector<std::pair<NType, std::string>>& values,
                               const std::function<std::string(const std::vector<std::string>&)>& operation) {
        const size_t id = temp_id_++;
        std::ostringstream out;
        std::vector<std::string> names;
        out << "({ ";
        for (size_t i = 0; i < values.size(); i++) {
            names.push_back("__eval_" + std::to_string(id) + "_" + std::to_string(i));
            out << c_type(values[i].first) << " " << names.back() << " = (" << values[i].second
                << "); ";
            if (can_fail(values[i].second)) out << "if (*__err) return 0; ";
        }
        out << operation(names) << "; })";
        return out.str();
    }

    std::string safe_div(FnInfo& fn, const ExprPtr& e) {
        const NType type = infer_expr_type(fns_, fn, e);
        return ordered_values({{type, expr(fn, e->kids().left)}, {type, expr(fn, e->kids().right)}},
            [&](const std::vector<std::string>& v) {
                return std::string(type == NType::Float ? "csy_safe_div_f(" : "csy_safe_div_i(") +
                    v[0] + ", " + v[1] + ", __err, " + site_id(fn, e->tok) + ")";
            });
    }

    std::string safe_integer_arithmetic(TokenType op, const std::string& left, const std::string& right,
                                        const std::string& site) {
        const char* helper = op == TokenType::PLUS ? "csy_safe_add_i" :
                             op == TokenType::MINUS ? "csy_safe_sub_i" :
                             op == TokenType::STAR ? "csy_safe_mul_i" :
                             op == TokenType::SLASH ? "csy_safe_div_i" : "csy_safe_mod_i";
        return ordered_values({{NType::Int, left}, {NType::Int, right}},
            [&](const std::vector<std::string>& v) {
                return std::string(helper) + "(" + v[0] + ", " + v[1] + ", __err, " + site + ")";
            });
    }

    static std::string float_literal(double v) {
        char buf[40];
        std::snprintf(buf, sizeof(buf), "%.17g", v);
        std::string s = buf;
        if (s.find_first_of(".eEnN") == std::string::npos) s += ".0";
        return s;
    }

    static std::string string_literal(const std::string& value) {
        std::string result = "\"";
        for (unsigned char byte : value) {
            char escape[5];
            std::snprintf(escape, sizeof escape, "\\%03o", byte);
            result += escape;
        }
        return result + "\"";
    }

    std::string vector_push_text(FnInfo& fn, const std::string& owner, const ExprPtr& item) {
        const int operation = vector_push_operation(fns_, fn, item);
        std::ostringstream out;
        out << "{ struct { const void* owner; "
            << (operation == -3 ? "double" : operation == -6 ? "CsyVec*" : operation == -7 ? "const char*" :
                operation == -21 ? "const void*" : "long long")
            << " value;" << (operation == -7 ? " size_t size;" : "") << " } capture = { " << owner << ", ";
        if (operation == -7) {
            out << string_literal(item->str_val) << ", " << item->str_val.size();
        } else if (operation == -8) out << "0";
        else out << expr(fn, item);
        out << " }; if (*__err) return 0; __fallback(__ctx, " << operation
            << ", &capture, __err); if (*__err) return 0; } ";
        return out.str();
    }

    std::string string_pair(FnInfo& fn, int operation, const ExprPtr& left, const ExprPtr& right) {
        const bool right_is_pointer = operation != -18;
        return "({ struct { long long first, second; } operands; "
            "operands.first = (long long)(intptr_t)(" + expr(fn, left) + "); if (*__err) return 0; "
            "operands.second = " + (right_is_pointer ? "(long long)(intptr_t)(" : "(") + expr(fn, right) +
            "); if (*__err) return 0; __fallback(__ctx, " + std::to_string(operation) + ", &operands, __err); })";
    }

    std::string expr(FnInfo& fn, const ExprPtr& e) {
        if (!e) return "0LL";
        switch (e->kind) {
            case ExprKind::DictLiteral: {
                const std::string name = "__dict_" + std::to_string(temp_id_++);
                std::ostringstream out;
                out << "({ const void* " << name << " = (const void*)(intptr_t)__fallback(__ctx, -24, 0, __err); "
                    << "if (*__err) return 0; ";
                for (const auto& [key, value] : e->kids().dict_pairs)
                    out << dict_set_text(fn, name, key, value) << " ";
                out << name << "; })";
                return out.str();
            }
            case ExprKind::VectorLiteral: {
                const std::string name = "__vector_" + std::to_string(temp_id_++);
                std::ostringstream out;
                out << "({ CsyVec* " << name << " = (CsyVec*)(intptr_t)__fallback(__ctx, -4, 0, __err); if (*__err) return 0; ";
                for (const auto& item : e->kids().elements)
                    out << vector_push_text(fn, name + "->owner", item);
                out << name << "; })";
                return out.str();
            }
            case ExprKind::None: return "0LL";
            case ExprKind::String:
                return "({ struct { long long bytes, length; } literal = { (long long)(intptr_t)" +
                    string_literal(e->str_val) + ", " + std::to_string(e->str_val.size()) +
                    " }; (const void*)(intptr_t)__fallback(__ctx, -16, &literal, __err); })";
            case ExprKind::Int: return std::to_string(e->int_val) + "LL";
            case ExprKind::Bool: return e->bool_val ? "1LL" : "0LL";
            case ExprKind::Float: return float_literal(e->float_val);
            case ExprKind::Ident: return vname(e->name);
            case ExprKind::Unary:
                if (e->op == TokenType::MINUS) {
                    const std::string operand = expr(fn, e->kids().operand);
                    if (infer_expr_type(fns_, fn, e->kids().operand) == NType::Int)
                        return "csy_safe_neg_i(" + operand + ", __err, " + site_id(fn, e->tok) + ")";
                    return "(-(" + operand + "))";
                }
                return "(!" + truthy(fn, e->kids().operand) + ")";
            case ExprKind::Binary: {
                if (infer_expr_type(fns_, fn, e->kids().left) == NType::String &&
                    infer_expr_type(fns_, fn, e->kids().right) == NType::String) {
                    if (e->op == TokenType::PLUS)
                        return "(const void*)(intptr_t)" + string_pair(fn, -17, e->kids().left, e->kids().right);
                    const char* comparison = e->op == TokenType::EQ ? "==" : e->op == TokenType::NEQ ? "!=" :
                        e->op == TokenType::LT ? "<" : e->op == TokenType::LE ? "<=" :
                        e->op == TokenType::GT ? ">" : e->op == TokenType::GE ? ">=" : nullptr;
                    if (comparison)
                        return "(" + string_pair(fn, -20, e->kids().left, e->kids().right) + " " + comparison + " 0)";
                }
                if (e->op == TokenType::SLASH) return "(" + safe_div(fn, e) + ")";
                if (e->op == TokenType::PERCENT && infer_expr_type(fns_, fn, e) == NType::Float) {
                    return "({ double __mod_l = " + expr(fn, e->kids().left) + "; if (*__err) return 0; double __mod_r = " +
                        expr(fn, e->kids().right) + "; if (*__err) return 0; csy_safe_mod_f(__mod_l, __mod_r, __err, " + site_id(fn, e->tok) + "); })";
                }
                if ((e->op == TokenType::PLUS || e->op == TokenType::MINUS ||
                     e->op == TokenType::STAR || e->op == TokenType::PERCENT) &&
                    infer_expr_type(fns_, fn, e) == NType::Int) {
                    return safe_integer_arithmetic(e->op, expr(fn, e->kids().left), expr(fn, e->kids().right), site_id(fn, e->tok));
                }
                if (e->op == TokenType::AND || e->op == TokenType::OR) {
                    return "({ long long __logic_l = (" + truthy(fn, e->kids().left) +
                        "); if (*__err) return 0; __logic_l " + (e->op == TokenType::AND ? "&&" : "||") +
                        " ({ long long __logic_r = (" + truthy(fn, e->kids().right) +
                        "); if (*__err) return 0; __logic_r; }); })";
                }
                if (e->op == TokenType::LT || e->op == TokenType::GT || e->op == TokenType::LE ||
                    e->op == TokenType::GE || e->op == TokenType::EQ || e->op == TokenType::NEQ) {
                    const NType lt = infer_expr_type(fns_, fn, e->kids().left);
                    const NType rt = infer_expr_type(fns_, fn, e->kids().right);
                    const int code = e->op == TokenType::EQ ? 0 : e->op == TokenType::NEQ ? 1 :
                                     e->op == TokenType::LT ? 2 : e->op == TokenType::GT ? 3 :
                                     e->op == TokenType::LE ? 4 : 5;
                    static const char* const ops[] = {"==", "!=", "<", ">", "<=", ">="};
                    std::string result = std::string("(__cmp_l ") + ops[code] + " __cmp_r)";
                    if ((lt == NType::Bool || rt == NType::Bool) && lt != rt)
                        result = e->op == TokenType::EQ ? "0LL" : "1LL";
                    else if (lt == NType::Int && rt == NType::Float)
                        result = "csy_cmp_mixed(__cmp_l, __cmp_r, 1, " + std::to_string(code) + ")";
                    else if (lt == NType::Float && rt == NType::Int)
                        result = "csy_cmp_mixed(__cmp_r, __cmp_l, 0, " + std::to_string(code) + ")";
                    return "({ " + c_type(lt) + " __cmp_l = " + expr(fn, e->kids().left) +
                        "; if (*__err) return 0; " + c_type(rt) + " __cmp_r = " + expr(fn, e->kids().right) +
                        "; if (*__err) return 0; " + result + "; })";
                }
                const char* op =
                    e->op == TokenType::PLUS ? "+" : e->op == TokenType::MINUS ? "-" :
                    e->op == TokenType::STAR ? "*" : e->op == TokenType::PERCENT ? "%" :
                    e->op == TokenType::LT ? "<" : e->op == TokenType::GT ? ">" :
                    e->op == TokenType::LE ? "<=" : e->op == TokenType::GE ? ">=" :
                    e->op == TokenType::EQ ? "==" : e->op == TokenType::NEQ ? "!=" :
                    e->op == TokenType::AND ? "&&" : "||";
                return ordered_values({{NType::Float, expr(fn, e->kids().left)},
                                       {NType::Float, expr(fn, e->kids().right)}},
                    [&](const std::vector<std::string>& v) { return "(" + v[0] + " " + op + " " + v[1] + ")"; });
            }
            case ExprKind::Call: {
                const std::string& name = e->kids().callee->name;
                if (name == kHasCall)
                    return dict_get_text(fn, e->kids().args[0], e->kids().args[1], NType::Bool, -28);
                if (name == kLenCall) {
                    if (is_dict_type(infer_expr_type(fns_, fn, e->kids().args[0])))
                        return "({ const void* value = " + expr(fn, e->kids().args[0]) +
                            "; if (*__err) return 0; __fallback(__ctx, -27, value, __err); })";
                    if (infer_expr_type(fns_, fn, e->kids().args[0]) == NType::String)
                        return "({ const void* value = " + expr(fn, e->kids().args[0]) +
                            "; if (*__err) return 0; __fallback(__ctx, -19, value, __err); })";
                    if (!e->aux().native_fallback_func.empty() &&
                        infer_expr_type(fns_, fn, e->kids().args[0]) == NType::Opaque) {
                        const int fallback = fallback_indices_.at(e->aux().native_fallback_func);
                        return "__fallback(__ctx, " + std::to_string(fallback) + ", " +
                               vname(e->kids().args[0]->name) + ", __err)";
                    }
                    return param_is_tagged(fn, e->kids().args[0]->name) ? vname(e->kids().args[0]->name) + "->length" : "len_" + e->kids().args[0]->name;
                }
                auto mit = math_whitelist().find(name);
                if (mit != math_whitelist().end()) {
                    if (mit->second.kind == MathKind::ToBool)
                        return e->kids().args.empty() ? "0LL" : truthy(fn, e->kids().args[0]);
                    if (numeric_op(name) >= 0 && infer_expr_type(fns_, fn, e) == NType::Int) {
                        const std::string rhs = e->kids().args.size() == 2 ? expr(fn, e->kids().args[1]) : "0LL";
                        return "({ long long __num_l = " + expr(fn, e->kids().args[0]) + "; if (*__err) return 0; long long __num_r = " + rhs +
                            "; if (*__err) return 0; csy_numeric_i(__num_l, __num_r, " + std::to_string(numeric_op(name)) + ", __err, " + site_id(fn, e->tok) + "); })";
                    }
                    if (name == "__pow" || name == "__floordiv") {
                        const size_t id = temp_id_++;
                        const std::string left = "__pow_left_" + std::to_string(id);
                        const std::string right = "__pow_right_" + std::to_string(id);
                        return "({ double " + left + " = (double)(" + expr(fn, e->kids().args[0]) +
                               "); if (*__err) return 0; double " + right + " = (double)(" +
                               expr(fn, e->kids().args[1]) + "); if (*__err) return 0; " +
                               (name == "__pow" ? "pow(" + left + ", " + right + ")" : "floor(" + left + " / " + right + ")") + "; })";
                    }
                    if (mit->second.kind == MathKind::ToInt) {
                        if (e->kids().args.empty()) return "0LL";
                        const ExprPtr& value = e->kids().args[0];
                        if (infer_expr_type(fns_, fn, value) == NType::Float) {
                            return "csy_safe_to_int_f((double)(" + expr(fn, value) + "), __err, " + site_id(fn, e->tok) + ")";
                        }
                        return expr(fn, value);
                    }
                    if (mit->second.kind == MathKind::Promote2) {
                        NType a = infer_expr_type(fns_, fn, e->kids().args[0]), b = infer_expr_type(fns_, fn, e->kids().args[1]);
                        bool is_float = (a == NType::Float || b == NType::Float);
                        std::string f = (name == "max") ? (is_float ? "csy_fmax" : "csy_max_i")
                                                        : (is_float ? "csy_fmin" : "csy_min_i");
                        const NType type = is_float ? NType::Float : NType::Int;
                        return ordered_values({{type, expr(fn, e->kids().args[0])}, {type, expr(fn, e->kids().args[1])}},
                            [&](const std::vector<std::string>& v) { return f + "(" + v[0] + ", " + v[1] + ")"; });
                    }
                    std::vector<std::pair<NType, std::string>> values;
                    for (const auto& arg : e->kids().args) values.emplace_back(NType::Float, expr(fn, arg));
                    return ordered_values(values, [&](const std::vector<std::string>& v) {
                        std::string t = mit->second.c_expr_template;
                        for (size_t i = 0; i < v.size(); i++) {
                            const std::string ph = "{" + std::to_string(i) + "}";
                            size_t pos = 0;
                            while ((pos = t.find(ph, pos)) != std::string::npos) {
                                t.replace(pos, ph.size(), v[i]); pos += v[i].size();
                            }
                        }
                        return "(" + t + ")";
                    });
                }
                std::string key;
                callee_key(fns_, fn, e, key);
                const FnInfo& callee = fns_.at(key);
                {
                    const size_t id = temp_id_++;
                    std::ostringstream staged, call;
                    call << fname(callee) << "(";
                    for (size_t i = 0; i < e->kids().args.size(); i++) {
                        const ExprPtr& arg = e->kids().args[i];
                        const std::string v = "__csy_arg_v_" + std::to_string(id) + "_" + std::to_string(i);
                        const std::string t = "__csy_arg_t_" + std::to_string(id) + "_" + std::to_string(i);
                        switch (callee.sig[i]) {
                            case 'A':
                                staged << " double* " << v << " = " << vname(arg->name) << ";"
                                       << " long long __csy_arg_n_" << id << "_" << i << " = len_" << arg->name << ";";
                                call << v << ", __csy_arg_n_" << id << "_" << i << ", ";
                                break;
                            case 'J':
                                staged << " long long* " << v << " = " << vname(arg->name) << ";"
                                       << " long long __csy_arg_n_" << id << "_" << i << " = len_" << arg->name << ";";
                                call << v << ", __csy_arg_n_" << id << "_" << i << ", ";
                                break;
                            case 'a': case 'j': case 'b': case 'v': case 'w': case 'q': case 'u': case 'x': case 'y': case 's':
                                staged << " CsyVec* " << v << " = " << expr(fn, arg) << "; if (*__err) return 0;"
                                       << " long long __csy_arg_n_" << id << "_" << i << " = " << v << "->length;";
                                call << v << ", __csy_arg_n_" << id << "_" << i << ", ";
                                break;
                            case 'D': case 'G': case 'T': case 'H': case 'K': case 'S':
                                staged << " const void* " << v << " = " << expr(fn, arg) << ";";
                                call << v << ", ";
                                break;
                            case 'O':
                                staged << " void* " << v << " = (void*)" << vname(arg->name)
                                       << (param_is_tagged(fn, arg->name) ? "->owner" : "") << ";";
                                call << v << ", ";
                                break;
                            case 'B': case 'I':
                                staged << " long long " << v << " = (long long)(" << expr(fn, arg) << ");";
                                call << v << ", ";
                                break;
                            case 'M':
                                staged << " double " << v << " = (double)(" << expr(fn, arg) << ");"
                                       << " int " << t << " = " << tag_expr(fn, arg) << ";";
                                call << v << ", " << t << ", ";
                                break;
                            default:
                                staged << " double " << v << " = (double)(" << expr(fn, arg) << ");";
                                call << v << ", ";
                                break;
                        }
                        staged << " if (*__err) return 0;";
                    }
                    for (size_t i = 0; i < callee.global_params.size(); i++) {
                        const size_t p = callee.user_param_count + i;
                        const std::string value = vname(callee.global_params[i]);
                        if ((callee.sig[p] == 'I' || callee.sig[p] == 'B')) call << "(long long)(" << value << "), ";
                        else call << "(double)(" << value << "), ";
                    }
                    call << "__ctx, __fallback, __depth + 1, __err";
                    if (returns_maybe_int(callee)) call << ", &" << call_tag_name(e);
                    call << ")";
                    return "({" + staged.str() + " " + call.str() + "; })";
                }
            }
            case ExprKind::Index: {
                const auto& receiver = e->kids().object;
                if (is_dict_type(infer_expr_type(fns_, fn, receiver)))
                    return dict_get_text(fn, receiver, e->kids().index, infer_expr_type(fns_, fn, e));
                if (infer_expr_type(fns_, fn, receiver) == NType::String)
                    return "(const void*)(intptr_t)" + string_pair(fn, -18, receiver, e->kids().index);
                if (fast_index_.count(e.get())) return vname(receiver->name) + "[" + plain_index(e->kids().index) + "]";
                std::ostringstream out;
                out << "({ ";
                std::string array, length;
                stage_index_receiver(out, fn, receiver, array, length);
                const NType type = infer_expr_type(fns_, fn, e);
                const std::string index = expr(fn, e->kids().index);
                if (type == NType::Bool || type == NType::String || is_array_type(type)) {
                    const bool nested = is_array_type(type);
                    out << "struct { CsyVec* view; long long index; } capture = { " << array << ", "
                        << index << " }; if (*__err) return 0; long long r = __fallback(__ctx, "
                        << (nested ? "-9" : type == NType::String ? "-22" : "-10")
                        << ", &capture, __err); if (*__err) return 0; "
                        << (nested ? "(CsyVec*)(intptr_t)r" : type == NType::String ? "(const void*)(intptr_t)r" : "r") << "; })";
                } else {
                    const bool integer = type == NType::Int;
                    const bool tagged = indexed_view(fn, receiver);
                    out << (tagged ? (integer ? "csy_tv_get_i(" : "csy_tv_get_f(")
                                   : (integer ? "csy_i64_array_get(" : "csy_array_get("))
                        << array << ", " << length << ", (long long)(" << index << "), __err"
                        << (tagged ? "" : ", " + site_id(fn, e->tok)) << "); })";
                }
                return out.str();
            }
            default:
                return "0";
        }
    }

    std::string tag_expr(FnInfo& fn, const ExprPtr& e) {
        if (!e) return "0";
        switch (e->kind) {
            case ExprKind::Int: return "0";
            case ExprKind::Float: return "1";
            case ExprKind::Ident: {
                auto t = fn.local_types.find(e->name);
                if (t == fn.local_types.end() || t->second != NType::Float) return "0";
                return has_dynamic_tag(fn, e->name) ? tag_name(e->name) : "1";
            }
            case ExprKind::Unary:
                return e->op == TokenType::MINUS ? tag_expr(fn, e->kids().operand) : "0";
            case ExprKind::Binary:
                if (e->op == TokenType::PLUS || e->op == TokenType::MINUS || e->op == TokenType::STAR ||
                    e->op == TokenType::SLASH || e->op == TokenType::PERCENT)
                    return "(" + tag_expr(fn, e->kids().left) + " | " + tag_expr(fn, e->kids().right) + ")";
                return "0";
            case ExprKind::Index: return infer_expr_type(fns_, fn, e) == NType::Float ? "1" : "0";
            case ExprKind::Call: {
                const std::string& name = e->kids().callee->name;
                auto mit = math_whitelist().find(name);
                if (mit != math_whitelist().end()) {
                    if (numeric_op(name) >= 0) return infer_expr_type(fns_, fn, e) == NType::Float ? "1" : "0";
                    if (mit->second.kind == MathKind::Pred1 || mit->second.kind == MathKind::ToInt || mit->second.kind == MathKind::ToBool) return "0";
                    if (mit->second.kind != MathKind::Promote2) return "1";
                    return "(" + tag_expr(fn, e->kids().args[0]) + " | " + tag_expr(fn, e->kids().args[1]) + ")";
                }
                std::string key;
                if (!callee_key(fns_, fn, e, key)) return "0";
                const FnInfo& callee = fns_.at(key);
                return returns_maybe_int(callee) ? call_tag_name(e) : (callee.return_type == NType::Float ? "1" : "0");
            }
            default: return "0";
        }
    }
};
