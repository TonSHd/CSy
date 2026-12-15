#pragma once

#include <cstdint>
#include <climits>
#include <vector>

namespace csy {
namespace x64 {

enum Reg { RAX = 0, RCX = 1, RDX = 2, RBX = 3, RSP = 4, RBP = 5, RSI = 6, RDI = 7,
           R8 = 8, R9, R10, R11, R12, R13, R14, R15 };
enum Cond { CC_O = 0x0, CC_B = 0x2, CC_AE = 0x3, CC_E = 0x4, CC_NE = 0x5, CC_BE = 0x6, CC_A = 0x7,
            CC_S = 0x8, CC_NS = 0x9, CC_P = 0xA, CC_NP = 0xB, CC_L = 0xC, CC_GE = 0xD, CC_LE = 0xE, CC_G = 0xF };

class Asm {
public:
    std::vector<uint8_t> code;

    int new_label() { labels_.push_back({-1, {}}); return (int)labels_.size() - 1; }
    void bind(int l) {
        labels_[l].pos = (int)code.size();
        for (size_t at : labels_[l].fixups) patch32(at, (int32_t)(labels_[l].pos - (int)(at + 4)));
        labels_[l].fixups.clear();
    }
    bool all_bound() const { for (const auto& l : labels_) if (l.pos < 0 && !l.fixups.empty()) return false; return true; }
    size_t pos() const { return code.size(); }

    void b(uint8_t v) { code.push_back(v); }
    void d32(int32_t v) { for (int i = 0; i < 4; i++) code.push_back((uint8_t)((uint32_t)v >> (8 * i))); }
    void d64(uint64_t v) { for (int i = 0; i < 8; i++) code.push_back((uint8_t)(v >> (8 * i))); }
    void patch32(size_t at, int32_t v) { for (int i = 0; i < 4; i++) code[at + i] = (uint8_t)((uint32_t)v >> (8 * i)); }

    void rex(bool w, int reg, int rm, bool force = false) {
        const uint8_t r = (uint8_t)(0x40 | (w ? 8 : 0) | (((reg >> 3) & 1) << 2) | ((rm >> 3) & 1));
        if (r != 0x40 || force) b(r);
    }
    void modrm_rr(int reg, int rm) { b((uint8_t)(0xC0 | ((reg & 7) << 3) | (rm & 7))); }
    void modrm_mem(int reg, int base, int32_t disp) {
        const bool small = disp >= -128 && disp <= 127;
        b((uint8_t)((small ? 0x40 : 0x80) | ((reg & 7) << 3) | ((base & 7) == 4 ? 4 : (base & 7))));
        if ((base & 7) == 4) b(0x24);
        if (small) b((uint8_t)(int8_t)disp);
        else d32(disp);
    }

    void mov_rr(int dst, int src) { rex(true, src, dst); b(0x89); modrm_rr(src, dst); }
    void mov_ri(int dst, int64_t imm) {
        if (imm >= 0 && imm <= INT32_MAX) { rex(false, 0, dst); b((uint8_t)(0xB8 + (dst & 7))); d32((int32_t)imm); }
        else if (imm >= INT32_MIN && imm <= INT32_MAX) { rex(true, 0, dst); b(0xC7); modrm_rr(0, dst); d32((int32_t)imm); }
        else { rex(true, 0, dst); b((uint8_t)(0xB8 + (dst & 7))); d64((uint64_t)imm); }
    }
    void mov_rm(int dst, int base, int32_t disp) { rex(true, dst, base); b(0x8B); modrm_mem(dst, base, disp); }
    void mov_mr(int base, int32_t disp, int src) { rex(true, src, base); b(0x89); modrm_mem(src, base, disp); }
    void mov_rm_idx(int dst, int base, int index) {
        const uint8_t r = (uint8_t)(0x48 | (((dst >> 3) & 1) << 2) |
                                    (((index >> 3) & 1) << 1) | ((base >> 3) & 1));
        b(r); b(0x8B); b((uint8_t)(0x04 | ((dst & 7) << 3)));
        b((uint8_t)(0xC0 | ((index & 7) << 3) | (base & 7)));
    }
    void mov_mr_idx(int base, int index, int src) {
        const uint8_t r = (uint8_t)(0x48 | (((src >> 3) & 1) << 2) |
                                    (((index >> 3) & 1) << 1) | ((base >> 3) & 1));
        b(r); b(0x89); b((uint8_t)(0x04 | ((src & 7) << 3)));
        b((uint8_t)(0xC0 | ((index & 7) << 3) | (base & 7)));
    }
    void mov_m32_imm(int base, int32_t disp, int32_t imm) { rex(false, 0, base); b(0xC7); modrm_mem(0, base, disp); d32(imm); }
    void mov_m32r(int base, int32_t disp, int src) { rex(false, src, base); b(0x89); modrm_mem(src, base, disp); }
    void cmp_m32_imm8(int base, int32_t disp, int8_t imm) { rex(false, 0, base); b(0x83); modrm_mem(7, base, disp); b((uint8_t)imm); }
    void alu_rr(uint8_t opcode, int dst, int src) { rex(true, src, dst); b(opcode); modrm_rr(src, dst); }
    void alu_ri(int ext, int dst, int32_t imm) {
        rex(true, 0, dst);
        if (imm >= -128 && imm <= 127) { b(0x83); modrm_rr(ext, dst); b((uint8_t)(int8_t)imm); }
        else { b(0x81); modrm_rr(ext, dst); d32(imm); }
    }
    void cmp_rm(int reg, int base, int32_t disp) { rex(true, reg, base); b(0x3B); modrm_mem(reg, base, disp); }
    void imul_rr(int dst, int src) { rex(true, dst, src); b(0x0F); b(0xAF); modrm_rr(dst, src); }
    void imul_rri(int dst, int src, int32_t imm) {
        rex(true, dst, src);
        if (imm >= -128 && imm <= 127) { b(0x6B); modrm_rr(dst, src); b((uint8_t)(int8_t)imm); }
        else { b(0x69); modrm_rr(dst, src); d32(imm); }
    }
    void idiv_r(int r) { rex(true, 0, r); b(0xF7); modrm_rr(7, r); }
    void neg_r(int r) { rex(true, 0, r); b(0xF7); modrm_rr(3, r); }
    void cqo() { b(0x48); b(0x99); }
    void shift_ri(int ext, int r, uint8_t n) { rex(true, 0, r); b(0xC1); modrm_rr(ext, r); b(n); }
    void imul1(int r) { rex(true, 0, r); b(0xF7); modrm_rr(5, r); }
    void sqrtsd(int d, int s) { sse_rr(0xF2, 0x51, d, s); }
    void andpd(int d, int s) { sse_rr(0x66, 0x54, d, s); }
    void inc_m(int base, int32_t disp) { rex(true, 0, base); b(0xFF); modrm_mem(0, base, disp); }
    void inc_r(int r) { rex(true, 0, r); b(0xFF); modrm_rr(0, r); }
    void dec_r(int r) { rex(true, 0, r); b(0xFF); modrm_rr(1, r); }
    void lea(int dst, int base, int32_t disp) { rex(true, dst, base); b(0x8D); modrm_mem(dst, base, disp); }
    void lea_rip(int dst, int label) { rex(true, dst, 0); b(0x8D); b(0x05 | ((dst & 7) << 3)); ref(label); }
    void push_r(int r) { if (r >= 8) b(0x41); b((uint8_t)(0x50 + (r & 7))); }
    void pop_r(int r) { if (r >= 8) b(0x41); b((uint8_t)(0x58 + (r & 7))); }
    void push_m(int base, int32_t disp) { rex(false, 0, base); b(0xFF); modrm_mem(6, base, disp); }
    void ret() { b(0xC3); }
    void leave() { b(0xC9); }
    void call_got(int slot, size_t got_base_pos) {
        b(0xFF); b(0x15);
        const int64_t target = (int64_t)(got_base_pos + (size_t)slot * 8);
        d32((int32_t)(target - (int64_t)(code.size() + 4)));
    }
    void jmp(int l) { b(0xE9); ref(l); }
    void jcc(int cc, int l) { b(0x0F); b((uint8_t)(0x80 | cc)); ref(l); }
    void call(int l) { b(0xE8); ref(l); }
    void call_r(int r) { b(0xFF); b((uint8_t)(0xD0 | r)); }

    void sse_rr(uint8_t prefix, uint8_t op, int dst, int src) { b(prefix); rex(false, dst, src); b(0x0F); b(op); modrm_rr(dst, src); }
    void sse_rm(uint8_t prefix, uint8_t op, int xmm, int base, int32_t disp) { b(prefix); rex(false, xmm, base); b(0x0F); b(op); modrm_mem(xmm, base, disp); }
    void movsd_load(int xmm, int base, int32_t disp) { sse_rm(0xF2, 0x10, xmm, base, disp); }
    void movsd_store(int base, int32_t disp, int xmm) { sse_rm(0xF2, 0x11, xmm, base, disp); }
    void sse_idx(uint8_t op, int xmm, int base, int index) {
        b(0xF2);
        const uint8_t r = (uint8_t)(0x40 | (((xmm >> 3) & 1) << 2) | (((index >> 3) & 1) << 1) | ((base >> 3) & 1));
        if (r != 0x40) b(r);
        b(0x0F); b(op);
        b((uint8_t)(0x04 | ((xmm & 7) << 3)));
        b((uint8_t)(0xC0 | ((index & 7) << 3) | (base & 7)));
    }
    void sse_idx_disp(uint8_t op, int xmm, int base, int index, int32_t disp) {
        b(0x66);
        const uint8_t r = (uint8_t)(0x40 | (((xmm >> 3) & 1) << 2) | (((index >> 3) & 1) << 1) | ((base >> 3) & 1));
        if (r != 0x40) b(r);
        b(0x0F); b(op);
        b((uint8_t)(0x84 | ((xmm & 7) << 3)));
        b((uint8_t)(0xC0 | ((index & 7) << 3) | (base & 7)));
        d32(disp);
    }
    void movupd_load_idx(int xmm, int base, int index, int32_t disp) { sse_idx_disp(0x10, xmm, base, index, disp); }
    void movupd_store_idx(int base, int index, int32_t disp, int xmm) { sse_idx_disp(0x11, xmm, base, index, disp); }
    void addpd(int d, int s) { sse_rr(0x66, 0x58, d, s); }
    void subpd(int d, int s) { sse_rr(0x66, 0x5C, d, s); }
    void mulpd(int d, int s) { sse_rr(0x66, 0x59, d, s); }
    void unpcklpd(int d, int s) { sse_rr(0x66, 0x14, d, s); }
    void movsd_load_idx(int xmm, int base, int index) { sse_idx(0x10, xmm, base, index); }
    void movsd_store_idx(int base, int index, int xmm) { sse_idx(0x11, xmm, base, index); }
    void addsd(int d, int s) { sse_rr(0xF2, 0x58, d, s); }
    void subsd(int d, int s) { sse_rr(0xF2, 0x5C, d, s); }
    void mulsd(int d, int s) { sse_rr(0xF2, 0x59, d, s); }
    void divsd(int d, int s) { sse_rr(0xF2, 0x5E, d, s); }
    void ucomisd(int a, int bb) { sse_rr(0x66, 0x2E, a, bb); }
    void xorpd(int d, int s) { sse_rr(0x66, 0x57, d, s); }
    void movapd(int d, int s) { sse_rr(0x66, 0x28, d, s); }
    void movq_xr(int xmm, int r) { b(0x66); rex(true, xmm, r); b(0x0F); b(0x6E); modrm_rr(xmm, r); }
    void movq_rx(int r, int xmm) { b(0x66); rex(true, xmm, r); b(0x0F); b(0x7E); modrm_rr(xmm, r); }
    void cvtsi2sd(int xmm, int r) { xorpd(xmm, xmm); b(0xF2); rex(true, xmm, r); b(0x0F); b(0x2A); modrm_rr(xmm, r); }
    void cvttsd2si(int r, int xmm) { b(0xF2); rex(true, r, xmm); b(0x0F); b(0x2C); modrm_rr(r, xmm); }

    void modrm_disp(int reg, int base, int32_t disp, int n) {
        const int r = (reg & 7) << 3;
        const int bs = base & 7;
        int mod;
        int32_t d8 = 0;
        if (disp == 0 && bs != 5) mod = 0;
        else if (disp % n == 0 && disp / n >= -128 && disp / n <= 127) { mod = 1; d8 = disp / n; }
        else mod = 2;
        b((uint8_t)((mod << 6) | r | (bs == 4 ? 4 : bs)));
        if (bs == 4) b(0x24);
        if (mod == 1) b((uint8_t)(int8_t)d8);
        else if (mod == 2) d32(disp);
    }
    void vex_prefix(int map, int pp, int w, int l, int reg, int vvvv, int rm) {
        b(0xC4);
        b((uint8_t)((((~(reg >> 3)) & 1) << 7) | (1 << 6) | (((~(rm >> 3)) & 1) << 5) | map));
        b((uint8_t)((w << 7) | (((~vvvv) & 15) << 3) | (l << 2) | pp));
    }
    void vex_rr(int map, int pp, int w, int l, uint8_t op, int reg, int vvvv, int rm) {
        vex_prefix(map, pp, w, l, reg, vvvv, rm);
        b(op);
        modrm_rr(reg, rm);
    }
    void vex_rm(int map, int pp, int w, int l, uint8_t op, int reg, int vvvv, int base, int32_t disp) {
        vex_prefix(map, pp, w, l, reg, vvvv, base);
        b(op);
        modrm_disp(reg, base, disp, 1);
    }
    void evex_prefix(int map, int pp, int w, int ll, int reg, int vvvv, int rm, bool rm_is_reg, bool bcast) {
        b(0x62);
        const int x = rm_is_reg ? ((~(rm >> 4)) & 1) : 1;
        b((uint8_t)((((~(reg >> 3)) & 1) << 7) | (x << 6) | (((~(rm >> 3)) & 1) << 5) |
                    (((~(reg >> 4)) & 1) << 4) | map));
        b((uint8_t)((w << 7) | (((~vvvv) & 15) << 3) | 4 | pp));
        b((uint8_t)((ll << 5) | (bcast ? 16 : 0) | (((~(vvvv >> 4)) & 1) << 3)));
    }
    void evex_rr(int map, int pp, int w, int ll, uint8_t op, int reg, int vvvv, int rm) {
        evex_prefix(map, pp, w, ll, reg, vvvv, rm, true, false);
        b(op);
        modrm_rr(reg, rm);
    }
    void evex_rm(int map, int pp, int w, int ll, uint8_t op, int reg, int vvvv, int base, int32_t disp, int n) {
        evex_prefix(map, pp, w, ll, reg, vvvv, base, false, false);
        b(op);
        modrm_disp(reg, base, disp, n);
    }

    void vzeroupper() { b(0xC5); b(0xF8); b(0x77); }
    void vmovupd_load(int ymm, int base, int32_t disp) { vex_rm(1, 1, 0, 1, 0x10, ymm, 0, base, disp); }
    void vmovupd_store(int base, int32_t disp, int ymm) { vex_rm(1, 1, 0, 1, 0x11, ymm, 0, base, disp); }
    void vbroadcastsd(int ymm, int base, int32_t disp) { vex_rm(2, 1, 0, 1, 0x19, ymm, 0, base, disp); }
    void vfmadd231pd(int dst, int s1, int s2) { vex_rr(2, 1, 1, 1, 0xB8, dst, s1, s2); }
    void vaddpd_rr(int dst, int s1, int s2) { vex_rr(1, 1, 0, 1, 0x58, dst, s1, s2); }
    void vaddpd_rm(int dst, int s1, int base, int32_t disp) { vex_rm(1, 1, 0, 1, 0x58, dst, s1, base, disp); }
    void vmulpd_rr(int dst, int s1, int s2) { vex_rr(1, 1, 0, 1, 0x59, dst, s1, s2); }
    void vmaxpd_rr(int dst, int s1, int s2) { vex_rr(1, 1, 0, 1, 0x5F, dst, s1, s2); }
    void vxorpd_rr(int dst, int s1, int s2) { vex_rr(1, 1, 0, 1, 0x57, dst, s1, s2); }

    void zmovupd_load(int zmm, int base, int32_t disp) { evex_rm(1, 1, 1, 2, 0x10, zmm, 0, base, disp, 64); }
    void zmovupd_store(int base, int32_t disp, int zmm) { evex_rm(1, 1, 1, 2, 0x11, zmm, 0, base, disp, 64); }
    void zbroadcastsd(int zmm, int base, int32_t disp) { evex_rm(2, 1, 1, 2, 0x19, zmm, 0, base, disp, 8); }
    void zfmadd231pd(int dst, int s1, int s2) { evex_rr(2, 1, 1, 2, 0xB8, dst, s1, s2); }
    void zaddpd_rm(int dst, int s1, int base, int32_t disp) { evex_rm(1, 1, 1, 2, 0x58, dst, s1, base, disp, 64); }
    void zpxorq(int dst, int s1, int s2) { evex_rr(1, 1, 1, 2, 0xEF, dst, s1, s2); }

private:
    struct Label { int pos; std::vector<size_t> fixups; };
    std::vector<Label> labels_;
    void ref(int l) {
        const size_t at = code.size();
        d32(0);
        if (labels_[l].pos >= 0) patch32(at, (int32_t)(labels_[l].pos - (int)(at + 4)));
        else labels_[l].fixups.push_back(at);
    }
};

}
}
