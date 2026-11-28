#include "ai_gemm_internal.hpp"

#if defined(__x86_64__) && defined(__linux__)

#include "x64_asm.hpp"
#include <cpuid.h>
#include <cstring>
#include <sys/mman.h>

namespace csy {
namespace aik {

namespace {

bool os_enables(unsigned long long mask) {
    unsigned int lo = 0;
    unsigned int hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    const unsigned long long xcr0 = (static_cast<unsigned long long>(hi) << 32) | lo;
    return (xcr0 & mask) == mask;
}

struct CpuFlags {
    bool avx2_fma = false;
    bool avx512 = false;
};

CpuFlags detect_cpu() {
    CpuFlags flags;
    unsigned int a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return flags;
    const bool osxsave = (c >> 27) & 1;
    const bool avx = (c >> 28) & 1;
    const bool fma = (c >> 12) & 1;
    if (!osxsave || !avx || !fma || !os_enables(0x6)) return flags;
    unsigned int max_leaf = 0, unused = 0;
    __get_cpuid(0, &max_leaf, &unused, &unused, &unused);
    if (max_leaf < 7) return flags;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return flags;
    flags.avx2_fma = (b >> 5) & 1;
    flags.avx512 = flags.avx2_fma && ((b >> 16) & 1) && os_enables(0xE6);
    return flags;
}

const CpuFlags& cpu_flags() {
    static const CpuFlags flags = detect_cpu();
    return flags;
}

void* make_executable(const std::vector<uint8_t>& code) {
    const std::size_t page = 4096;
    const std::size_t size = (code.size() + page - 1) / page * page;
    void* memory = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (memory == MAP_FAILED) return nullptr;
    std::memcpy(memory, code.data(), code.size());
    if (mprotect(memory, size, PROT_READ | PROT_EXEC) != 0) {
        munmap(memory, size);
        return nullptr;
    }
    return memory;
}

struct Shape {
    bool wide = false;
    int mr = 0;
    int vectors = 0;
    int vector_bytes = 0;
    int b_reg = 0;
    int a_reg = 0;
    int a_regs = 2;
};

bool shape_for(Isa isa, int variant, Shape& s) {
    if (isa == Isa::Avx512) {
        s.wide = true;
        s.vector_bytes = 64;
        switch (variant) {
            case 0: s.mr = 12; s.vectors = 2; s.b_reg = 24; s.a_reg = 26; s.a_regs = 2; return true;
            case 1: s.mr = 24; s.vectors = 1; s.b_reg = 24; s.a_reg = 25; s.a_regs = 2; return true;
            case 2: s.mr = 8; s.vectors = 3; s.b_reg = 24; s.a_reg = 27; s.a_regs = 2; return true;
        }
        return false;
    }
    if (isa == Isa::Avx2) {
        s.wide = false;
        s.vector_bytes = 32;
        switch (variant) {
            case 0: s.mr = 6; s.vectors = 2; s.b_reg = 12; s.a_reg = 14; s.a_regs = 2; return true;
            case 1: s.mr = 12; s.vectors = 1; s.b_reg = 12; s.a_reg = 13; s.a_regs = 2; return true;
            case 2: s.mr = 4; s.vectors = 3; s.b_reg = 12; s.a_reg = 15; s.a_regs = 1; return true;
        }
    }
    return false;
}

int acc_reg(const Shape& s, int row, int v) { return row * s.vectors + v; }

void emit_zero(x64::Asm& a, const Shape& s, int r) {
    if (s.wide) a.zpxorq(r, r, r);
    else a.vxorpd_rr(r, r, r);
}

void emit_load(x64::Asm& a, const Shape& s, int r, int base, int32_t disp) {
    if (s.wide) a.zmovupd_load(r, base, disp);
    else a.vmovupd_load(r, base, disp);
}

void emit_store(x64::Asm& a, const Shape& s, int base, int32_t disp, int r) {
    if (s.wide) a.zmovupd_store(base, disp, r);
    else a.vmovupd_store(base, disp, r);
}

void emit_broadcast(x64::Asm& a, const Shape& s, int r, int base, int32_t disp) {
    if (s.wide) a.zbroadcastsd(r, base, disp);
    else a.vbroadcastsd(r, base, disp);
}

void emit_fma(x64::Asm& a, const Shape& s, int dst, int b, int bc) {
    if (s.wide) a.zfmadd231pd(dst, b, bc);
    else a.vfmadd231pd(dst, b, bc);
}

void emit_add_mem(x64::Asm& a, const Shape& s, int r, int base, int32_t disp) {
    if (s.wide) a.zaddpd_rm(r, r, base, disp);
    else a.vaddpd_rm(r, r, base, disp);
}

void emit_step(x64::Asm& a, const Shape& s, int unroll_index) {
    const int nr = s.vectors * (s.vector_bytes / 8);
    for (int v = 0; v < s.vectors; ++v) {
        emit_load(a, s, s.b_reg + v, x64::RDX, unroll_index * nr * 8 + v * s.vector_bytes);
    }
    for (int i = 0; i < s.mr; ++i) {
        const int bc = s.a_reg + (i % s.a_regs);
        emit_broadcast(a, s, bc, x64::RSI, (unroll_index * s.mr + i) * 8);
        for (int v = 0; v < s.vectors; ++v) {
            emit_fma(a, s, acc_reg(s, i, v), s.b_reg + v, bc);
        }
    }
}

std::vector<uint8_t> emit_kernel(const Shape& s) {
    using namespace x64;
    Asm a;
    const int nr = s.vectors * (s.vector_bytes / 8);
    for (int i = 0; i < s.mr; ++i) {
        for (int v = 0; v < s.vectors; ++v) emit_zero(a, s, acc_reg(s, i, v));
    }
    const int unroll = 4;
    const int rem = a.new_label();
    const int loop = a.new_label();
    const int remloop = a.new_label();
    const int store = a.new_label();
    const int overwrite = a.new_label();
    a.mov_rr(RAX, RDI);
    a.shift_ri(5, RAX, 2);
    a.alu_rr(0x85, RAX, RAX);
    a.jcc(CC_E, rem);
    a.bind(loop);
    for (int u = 0; u < unroll; ++u) emit_step(a, s, u);
    a.alu_ri(0, RSI, unroll * s.mr * 8);
    a.alu_ri(0, RDX, unroll * nr * 8);
    a.dec_r(RAX);
    a.jcc(CC_NE, loop);
    a.bind(rem);
    a.alu_ri(4, RDI, unroll - 1);
    a.jcc(CC_E, store);
    a.bind(remloop);
    emit_step(a, s, 0);
    a.alu_ri(0, RSI, s.mr * 8);
    a.alu_ri(0, RDX, nr * 8);
    a.dec_r(RDI);
    a.jcc(CC_NE, remloop);
    a.bind(store);
    a.shift_ri(4, R8, 3);
    a.alu_rr(0x85, R9, R9);
    a.jcc(CC_E, overwrite);
    a.mov_rr(RAX, RCX);
    for (int i = 0; i < s.mr; ++i) {
        for (int v = 0; v < s.vectors; ++v) emit_add_mem(a, s, acc_reg(s, i, v), RAX, v * s.vector_bytes);
        a.alu_rr(0x01, RAX, R8);
    }
    a.bind(overwrite);
    a.mov_rr(RAX, RCX);
    for (int i = 0; i < s.mr; ++i) {
        for (int v = 0; v < s.vectors; ++v) emit_store(a, s, RAX, v * s.vector_bytes, acc_reg(s, i, v));
        a.alu_rr(0x01, RAX, R8);
    }
    a.vzeroupper();
    a.ret();
    return a.code;
}

}

bool cpu_supports(Isa isa) {
    switch (isa) {
        case Isa::Portable: return true;
        case Isa::Avx2: return cpu_flags().avx2_fma;
        case Isa::Avx512: return cpu_flags().avx512;
    }
    return false;
}

int kernel_variant_count(Isa isa) {
    Shape probe;
    int count = 0;
    while (shape_for(isa, count, probe)) ++count;
    return count;
}

bool kernel_variant_shape(Isa isa, int variant, int& mr, int& nr) {
    Shape s;
    if (!shape_for(isa, variant, s)) return false;
    mr = s.mr;
    nr = s.vectors * (s.vector_bytes / 8);
    return true;
}

bool generate_kernel(Isa isa, int variant, Kernel& out) {
    if (isa == Isa::Portable || !cpu_supports(isa)) return false;
    Shape s;
    if (!shape_for(isa, variant, s)) return false;
    const std::vector<uint8_t> code = emit_kernel(s);
    void* memory = make_executable(code);
    if (!memory) return false;
    out.mr = s.mr;
    out.nr = s.vectors * (s.vector_bytes / 8);
    out.fn = reinterpret_cast<MicroFn>(memory);
    return true;
}

}
}

#else

namespace csy {
namespace aik {

bool cpu_supports(Isa isa) { return isa == Isa::Portable; }
int kernel_variant_count(Isa) { return 0; }
bool kernel_variant_shape(Isa, int, int&, int&) { return false; }
bool generate_kernel(Isa, int, Kernel&) { return false; }

}
}

#endif
