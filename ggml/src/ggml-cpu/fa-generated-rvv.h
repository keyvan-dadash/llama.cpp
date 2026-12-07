#pragma once

// Fixed FusionGen Llama-3.2-1B attention microkernel, copied from the
// generated T16 package (3 tokens x 4 GQA heads, BK64, PG4).
// Only the V row stride is parameterized for ordinary GGML cache views.
#if defined(__riscv_v) && defined(__riscv_zvfh)
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

namespace ggml_fa_generated {
static constexpr int min_i(int a,int b) { return a<b ? a:b; }
static constexpr int ceil_i(int a,int b) { return a/b+(a%b!=0); }
struct geometry { static constexpr int Dq=64, Dv=64, KCOL=64; };

static inline float exp_neg(float x) {
    if (x<=-85.0f) return 0.0f;
    if (x>=0.0f) return 1.0f;
    const int n=int(x*1.4426950408889634f-0.5f);
    const float r=x-float(n)*0.6931471805599453f;
    float p=1.0f/5040.0f;
    p=p*r+1.0f/720.0f; p=p*r+1.0f/120.0f; p=p*r+1.0f/24.0f;
    p=p*r+1.0f/6.0f; p=p*r+0.5f; p=p*r+1.0f; p=p*r+1.0f;
    const uint32_t bits=uint32_t(n+127)<<23;
    float pow2;
    __builtin_memcpy(&pow2,&bits,sizeof(pow2));
    return p*pow2;
}

static inline __attribute__((always_inline)) float max_64(vfloat32m2_t x, size_t vl) {
    return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m2_f32m1(x,__riscv_vfmv_v_f_f32m1(-__builtin_inff(),1),vl));
}
static inline __attribute__((always_inline)) void softmax_64(vfloat32m2_t x, const float *mask, float scale,
        float &m, float &l, float &alpha, float *pout, size_t vl) {
    x=__riscv_vfmul_vf_f32m2(x,scale,vl);
    if (mask) x=__riscv_vfadd_vv_f32m2(x,__riscv_vle32_v_f32m2(mask,vl),vl);
    const float mx=max_64(x,vl);
    if (mx==-__builtin_inff()) {
        alpha=1.0f;
        __riscv_vse32_v_f32m2(pout,__riscv_vfmv_v_f_f32m2(0.0f,vl),vl);
        return;
    }
    const float nm=mx>m ? mx : m;
    alpha=l!=0.0f ? exp_neg(m-nm) : 1.0f;
    m=nm;
    x=__riscv_vfsub_vf_f32m2(x,nm,vl);
    auto keep=__riscv_vmfgt_vf_f32m2_b16(x,-85.0f,vl);
    x=__riscv_vfmax_vf_f32m2(x,-85.0f,vl);
    auto n=__riscv_vfcvt_rtz_x_f_v_i32m2(__riscv_vfsub_vf_f32m2(__riscv_vfmul_vf_f32m2(x,1.4426950408889634f,vl),0.5f,vl),vl);
    x=__riscv_vfsub_vv_f32m2(x,__riscv_vfmul_vf_f32m2(__riscv_vfcvt_f_x_v_f32m2(n,vl),0.6931471805599453f,vl),vl);
    auto p=__riscv_vfmv_v_f_f32m2(1.0f/5040.0f,vl);
    p=__riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(p,x,vl),1.0f/720.0f,vl);
    p=__riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(p,x,vl),1.0f/120.0f,vl);
    p=__riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(p,x,vl),1.0f/24.0f,vl);
    p=__riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(p,x,vl),1.0f/6.0f,vl);
    p=__riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(p,x,vl),0.5f,vl);
    p=__riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(p,x,vl),1.0f,vl);
    p=__riscv_vfadd_vf_f32m2(__riscv_vfmul_vv_f32m2(p,x,vl),1.0f,vl);
    n=__riscv_vsll_vx_i32m2(__riscv_vadd_vx_i32m2(n,127,vl),23,vl);
    p=__riscv_vfmul_vv_f32m2(p,__riscv_vreinterpret_v_i32m2_f32m2(n),vl);
    p=__riscv_vmerge_vvm_f32m2(__riscv_vfmv_v_f_f32m2(0.0f,vl),p,keep,vl);
    l=l*alpha+__riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(p,__riscv_vfmv_v_f_f32m1(0.0f,1),vl));
    __riscv_vse32_v_f32m2(pout,p,vl);
}

struct attention_3x4_pg4 {
    static constexpr int tokens=3, heads=4, BK=64;
    static constexpr int PG=4, history_tile=BK*PG;
    template<class G,bool Full> static __attribute__((noinline)) void qk_block(int nt,int nh,int len,
            const _Float16 *kc,int kstride,const float *const *mask,float scale,
            const _Float16 *const *q,float *const *m,float *const *l,
            float (*p)[BK],float *alpha) {
        {
            const size_t vl=len;
            auto s0_0=__riscv_vfmv_v_f_f32m2(0.0f,vl);
            auto s0_1=__riscv_vfmv_v_f_f32m2(0.0f,vl);
            auto s0_2=__riscv_vfmv_v_f_f32m2(0.0f,vl);
            auto s0_3=__riscv_vfmv_v_f_f32m2(0.0f,vl);
            auto s1_0=__riscv_vfmv_v_f_f32m2(0.0f,vl);
            auto s1_1=__riscv_vfmv_v_f_f32m2(0.0f,vl);
            auto s1_2=__riscv_vfmv_v_f_f32m2(0.0f,vl);
            auto s1_3=__riscv_vfmv_v_f_f32m2(0.0f,vl);
            auto s2_0=__riscv_vfmv_v_f_f32m2(0.0f,vl);
            auto s2_1=__riscv_vfmv_v_f_f32m2(0.0f,vl);
            auto s2_2=__riscv_vfmv_v_f_f32m2(0.0f,vl);
            auto s2_3=__riscv_vfmv_v_f_f32m2(0.0f,vl);
            for (int d=0;d<G::Dq;++d) {
                auto k=__riscv_vle16_v_f16m1(kc+size_t(d)*kstride,vl);
                if (Full || (0<nt && 0<nh)) s0_0=__riscv_vfwmacc_vf_f32m2(s0_0,q[0][d],k,vl);
                if (Full || (0<nt && 1<nh)) s0_1=__riscv_vfwmacc_vf_f32m2(s0_1,q[1][d],k,vl);
                if (Full || (0<nt && 2<nh)) s0_2=__riscv_vfwmacc_vf_f32m2(s0_2,q[2][d],k,vl);
                if (Full || (0<nt && 3<nh)) s0_3=__riscv_vfwmacc_vf_f32m2(s0_3,q[3][d],k,vl);
                if (Full || (1<nt && 0<nh)) s1_0=__riscv_vfwmacc_vf_f32m2(s1_0,q[4][d],k,vl);
                if (Full || (1<nt && 1<nh)) s1_1=__riscv_vfwmacc_vf_f32m2(s1_1,q[5][d],k,vl);
                if (Full || (1<nt && 2<nh)) s1_2=__riscv_vfwmacc_vf_f32m2(s1_2,q[6][d],k,vl);
                if (Full || (1<nt && 3<nh)) s1_3=__riscv_vfwmacc_vf_f32m2(s1_3,q[7][d],k,vl);
                if (Full || (2<nt && 0<nh)) s2_0=__riscv_vfwmacc_vf_f32m2(s2_0,q[8][d],k,vl);
                if (Full || (2<nt && 1<nh)) s2_1=__riscv_vfwmacc_vf_f32m2(s2_1,q[9][d],k,vl);
                if (Full || (2<nt && 2<nh)) s2_2=__riscv_vfwmacc_vf_f32m2(s2_2,q[10][d],k,vl);
                if (Full || (2<nt && 3<nh)) s2_3=__riscv_vfwmacc_vf_f32m2(s2_3,q[11][d],k,vl);
            }
            if (Full || (0<nt && 0<nh)) softmax_64(s0_0,mask[0],scale,*m[0],*l[0],alpha[0],p[0],vl);
            if (Full || (0<nt && 1<nh)) softmax_64(s0_1,mask[0],scale,*m[1],*l[1],alpha[1],p[1],vl);
            if (Full || (0<nt && 2<nh)) softmax_64(s0_2,mask[0],scale,*m[2],*l[2],alpha[2],p[2],vl);
            if (Full || (0<nt && 3<nh)) softmax_64(s0_3,mask[0],scale,*m[3],*l[3],alpha[3],p[3],vl);
            if (Full || (1<nt && 0<nh)) softmax_64(s1_0,mask[1],scale,*m[4],*l[4],alpha[4],p[4],vl);
            if (Full || (1<nt && 1<nh)) softmax_64(s1_1,mask[1],scale,*m[5],*l[5],alpha[5],p[5],vl);
            if (Full || (1<nt && 2<nh)) softmax_64(s1_2,mask[1],scale,*m[6],*l[6],alpha[6],p[6],vl);
            if (Full || (1<nt && 3<nh)) softmax_64(s1_3,mask[1],scale,*m[7],*l[7],alpha[7],p[7],vl);
            if (Full || (2<nt && 0<nh)) softmax_64(s2_0,mask[2],scale,*m[8],*l[8],alpha[8],p[8],vl);
            if (Full || (2<nt && 1<nh)) softmax_64(s2_1,mask[2],scale,*m[9],*l[9],alpha[9],p[9],vl);
            if (Full || (2<nt && 2<nh)) softmax_64(s2_2,mask[2],scale,*m[10],*l[10],alpha[10],p[10],vl);
            if (Full || (2<nt && 3<nh)) softmax_64(s2_3,mask[2],scale,*m[11],*l[11],alpha[11],p[11],vl);
        }
    }
    template<class G,bool Full> static __attribute__((noinline)) void impl(int nt,int nh,int len,const _Float16 *kc,int kstride,
            const _Float16 *vc,size_t vstride,const float *const *mask,float scale,
            const _Float16 *const *q,float *const *u,float *const *m,float *const *l) {
        static_assert(G::Dv==64, "persistent PV requires full-head tile");
        static_assert((G::KCOL & (G::KCOL-1))==0 && (BK & (BK-1))==0 && G::KCOL%BK==0,
                      "persistent history tiles must align to packed K blocks");
        const int blocks=ceil_i(len,BK);
        alignas(64) float p[PG][tokens*heads][BK], alpha[PG][tokens*heads];
        for(int b=0;b<blocks;++b) {
            const int off=b*BK, bl=min_i(BK,len-off);
            // The group starts at a multiple of BK*PG. If it is smaller
            // than KCOL it cannot cross a KCOL boundary; otherwise it starts
            // on a KCOL boundary and can span several packed blocks.
            const auto *kb=kc+size_t(off/G::KCOL)*G::Dq*G::KCOL+off%G::KCOL;
            // Only active token pointers are read by QK (including tails).
            const float *mb[tokens];
            for(int t=0;t<nt;++t) mb[t]=mask[t] ? mask[t]+off:nullptr;
            qk_block<G,Full>(nt,nh,bl,kb,kstride,mb,scale,q,m,l,p[b],alpha[b]);
        }
        constexpr size_t vl=64;
        auto u0_0=__riscv_vfmv_v_f_f32m2(0.0f,vl);
        if (Full || (0<nt && 0<nh)) u0_0=__riscv_vle32_v_f32m2(u[0],vl);
        auto u0_1=__riscv_vfmv_v_f_f32m2(0.0f,vl);
        if (Full || (0<nt && 1<nh)) u0_1=__riscv_vle32_v_f32m2(u[1],vl);
        auto u0_2=__riscv_vfmv_v_f_f32m2(0.0f,vl);
        if (Full || (0<nt && 2<nh)) u0_2=__riscv_vle32_v_f32m2(u[2],vl);
        auto u0_3=__riscv_vfmv_v_f_f32m2(0.0f,vl);
        if (Full || (0<nt && 3<nh)) u0_3=__riscv_vle32_v_f32m2(u[3],vl);
        auto u1_0=__riscv_vfmv_v_f_f32m2(0.0f,vl);
        if (Full || (1<nt && 0<nh)) u1_0=__riscv_vle32_v_f32m2(u[4],vl);
        auto u1_1=__riscv_vfmv_v_f_f32m2(0.0f,vl);
        if (Full || (1<nt && 1<nh)) u1_1=__riscv_vle32_v_f32m2(u[5],vl);
        auto u1_2=__riscv_vfmv_v_f_f32m2(0.0f,vl);
        if (Full || (1<nt && 2<nh)) u1_2=__riscv_vle32_v_f32m2(u[6],vl);
        auto u1_3=__riscv_vfmv_v_f_f32m2(0.0f,vl);
        if (Full || (1<nt && 3<nh)) u1_3=__riscv_vle32_v_f32m2(u[7],vl);
        auto u2_0=__riscv_vfmv_v_f_f32m2(0.0f,vl);
        if (Full || (2<nt && 0<nh)) u2_0=__riscv_vle32_v_f32m2(u[8],vl);
        auto u2_1=__riscv_vfmv_v_f_f32m2(0.0f,vl);
        if (Full || (2<nt && 1<nh)) u2_1=__riscv_vle32_v_f32m2(u[9],vl);
        auto u2_2=__riscv_vfmv_v_f_f32m2(0.0f,vl);
        if (Full || (2<nt && 2<nh)) u2_2=__riscv_vle32_v_f32m2(u[10],vl);
        auto u2_3=__riscv_vfmv_v_f_f32m2(0.0f,vl);
        if (Full || (2<nt && 3<nh)) u2_3=__riscv_vle32_v_f32m2(u[11],vl);
        for (int b=0;b<blocks;++b) {
            const int off=b*BK, bl=min_i(BK,len-off);
            if (Full || (0<nt && 0<nh)) u0_0=__riscv_vfmul_vf_f32m2(u0_0,alpha[b][0],vl);
            if (Full || (0<nt && 1<nh)) u0_1=__riscv_vfmul_vf_f32m2(u0_1,alpha[b][1],vl);
            if (Full || (0<nt && 2<nh)) u0_2=__riscv_vfmul_vf_f32m2(u0_2,alpha[b][2],vl);
            if (Full || (0<nt && 3<nh)) u0_3=__riscv_vfmul_vf_f32m2(u0_3,alpha[b][3],vl);
            if (Full || (1<nt && 0<nh)) u1_0=__riscv_vfmul_vf_f32m2(u1_0,alpha[b][4],vl);
            if (Full || (1<nt && 1<nh)) u1_1=__riscv_vfmul_vf_f32m2(u1_1,alpha[b][5],vl);
            if (Full || (1<nt && 2<nh)) u1_2=__riscv_vfmul_vf_f32m2(u1_2,alpha[b][6],vl);
            if (Full || (1<nt && 3<nh)) u1_3=__riscv_vfmul_vf_f32m2(u1_3,alpha[b][7],vl);
            if (Full || (2<nt && 0<nh)) u2_0=__riscv_vfmul_vf_f32m2(u2_0,alpha[b][8],vl);
            if (Full || (2<nt && 1<nh)) u2_1=__riscv_vfmul_vf_f32m2(u2_1,alpha[b][9],vl);
            if (Full || (2<nt && 2<nh)) u2_2=__riscv_vfmul_vf_f32m2(u2_2,alpha[b][10],vl);
            if (Full || (2<nt && 3<nh)) u2_3=__riscv_vfmul_vf_f32m2(u2_3,alpha[b][11],vl);
            for(int j=0;j<bl;++j) {
                auto v=__riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(vc+size_t(off+j)*vstride,vl),vl);
                if (Full || (0<nt && 0<nh)) u0_0=__riscv_vfmacc_vf_f32m2(u0_0,p[b][0][j],v,vl);
                if (Full || (0<nt && 1<nh)) u0_1=__riscv_vfmacc_vf_f32m2(u0_1,p[b][1][j],v,vl);
                if (Full || (0<nt && 2<nh)) u0_2=__riscv_vfmacc_vf_f32m2(u0_2,p[b][2][j],v,vl);
                if (Full || (0<nt && 3<nh)) u0_3=__riscv_vfmacc_vf_f32m2(u0_3,p[b][3][j],v,vl);
                if (Full || (1<nt && 0<nh)) u1_0=__riscv_vfmacc_vf_f32m2(u1_0,p[b][4][j],v,vl);
                if (Full || (1<nt && 1<nh)) u1_1=__riscv_vfmacc_vf_f32m2(u1_1,p[b][5][j],v,vl);
                if (Full || (1<nt && 2<nh)) u1_2=__riscv_vfmacc_vf_f32m2(u1_2,p[b][6][j],v,vl);
                if (Full || (1<nt && 3<nh)) u1_3=__riscv_vfmacc_vf_f32m2(u1_3,p[b][7][j],v,vl);
                if (Full || (2<nt && 0<nh)) u2_0=__riscv_vfmacc_vf_f32m2(u2_0,p[b][8][j],v,vl);
                if (Full || (2<nt && 1<nh)) u2_1=__riscv_vfmacc_vf_f32m2(u2_1,p[b][9][j],v,vl);
                if (Full || (2<nt && 2<nh)) u2_2=__riscv_vfmacc_vf_f32m2(u2_2,p[b][10][j],v,vl);
                if (Full || (2<nt && 3<nh)) u2_3=__riscv_vfmacc_vf_f32m2(u2_3,p[b][11][j],v,vl);
            }
        }
        if (Full || (0<nt && 0<nh)) __riscv_vse32_v_f32m2(u[0],u0_0,vl);
        if (Full || (0<nt && 1<nh)) __riscv_vse32_v_f32m2(u[1],u0_1,vl);
        if (Full || (0<nt && 2<nh)) __riscv_vse32_v_f32m2(u[2],u0_2,vl);
        if (Full || (0<nt && 3<nh)) __riscv_vse32_v_f32m2(u[3],u0_3,vl);
        if (Full || (1<nt && 0<nh)) __riscv_vse32_v_f32m2(u[4],u1_0,vl);
        if (Full || (1<nt && 1<nh)) __riscv_vse32_v_f32m2(u[5],u1_1,vl);
        if (Full || (1<nt && 2<nh)) __riscv_vse32_v_f32m2(u[6],u1_2,vl);
        if (Full || (1<nt && 3<nh)) __riscv_vse32_v_f32m2(u[7],u1_3,vl);
        if (Full || (2<nt && 0<nh)) __riscv_vse32_v_f32m2(u[8],u2_0,vl);
        if (Full || (2<nt && 1<nh)) __riscv_vse32_v_f32m2(u[9],u2_1,vl);
        if (Full || (2<nt && 2<nh)) __riscv_vse32_v_f32m2(u[10],u2_2,vl);
        if (Full || (2<nt && 3<nh)) __riscv_vse32_v_f32m2(u[11],u2_3,vl);
    }
    template<class G> static inline void run(int nt,int nh,int len,const _Float16 *kc,int kstride,
            const _Float16 *vc,size_t vstride,const float *const *mask,float scale,
            const _Float16 *const *q,float *const *u,float *const *m,float *const *l) {
        if (nt==tokens && nh==heads) impl<G,true>(nt,nh,len,kc,kstride,vc,vstride,mask,scale,q,u,m,l);
        else impl<G,false>(nt,nh,len,kc,kstride,vc,vstride,mask,scale,q,u,m,l);
    }
};
} // namespace ggml_fa_generated

// Standalone GGML adapter. Keep the generated QK/softmax/PV unchanged,
// except for V stride. No Q/Wo fusion, no generated package dependency.
static void ggml_compute_forward_flash_attn_ext_generated(
        const ggml_compute_params * params, ggml_tensor * dst) {
    using A = ggml_fa_generated::attention_3x4_pg4;
    using G = ggml_fa_generated::geometry;
    static_assert(sizeof(_Float16) == sizeof(ggml_fp16_t), "FP16 storage");
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * v = dst->src[2];
    const auto * mask = dst->src[3];
    const auto * rows = dst->src[5];
    constexpr int D = 64, Hs = 4, T = 64, P = A::history_tile;
    constexpr int count = T*Hs;
    const int64_t L = rows ? rows->ne[0] : k->ne[1];
    const auto * idx = rows ? static_cast<const int32_t *>(rows->data) : nullptr;
    float scale;
    memcpy(&scale, dst->op_params, sizeof(scale));
    const size_t stride = ggml_fa_generated_stride();
    GGML_ASSERT(params->wdata && params->wsize >= stride*params->nth);
    auto * U = reinterpret_cast<float *>(static_cast<char *>(params->wdata) + params->ith*stride);
    float * M = U + count*D;
    float * S = M + count;
    float * mask32 = S + count;
    auto * Q = reinterpret_cast<_Float16 *>(mask32 + A::tokens*P);
    auto * K16 = Q + count*D;
    auto * V16 = K16 + P*D;
    int64_t first, last;
    ggml_fa_schedule_heads(32, 8, params->nth, params->ith, &first, &last);
    GGML_ASSERT(first%Hs == 0 && last%Hs == 0);
    for (int64_t h0 = first; h0 < last; h0 += Hs) {
        const int64_t kh = h0/Hs;
        // FP32 GGML Q is narrowed once, as in the generated projection's
        // FP16 handoff. Token-major within the four shared query heads.
        for (int t = 0; t < T; ++t) for (int h = 0; h < Hs; ++h) {
            const int r = t*Hs+h;
            const auto * src = reinterpret_cast<const float *>(static_cast<const char *>(q->data)
                + t*q->nb[1] + (h0+h)*q->nb[2]);
            __riscv_vse16_v_f16m1(Q+r*D,
                __riscv_vfncvt_f_f_w_f16m1(__riscv_vle32_v_f32m2(src,D),D),D);
        }
        std::fill(M, M+count, -INFINITY);
        std::fill(S, S+count, 0.0f);
        memset(U, 0, count*D*sizeof(float));
        const char * kbase = static_cast<const char *>(k->data) + kh*k->nb[2];
        const char * vbase = static_cast<const char *>(v->data) + kh*v->nb[2];
        // History-major within the CU, reusing one packed K group across
        // all 64 query tokens and all four heads. No cross-CU barrier.
        for (int64_t ic = 0; ic < L; ic += P) {
            const int len = std::min<int64_t>(P, L-ic);
            int64_t slots[P];
            bool contiguous = true;
            for (int j = 0; j < len; ++j) {
                slots[j] = idx ? std::max<int32_t>(idx[ic+j],0) : ic+j;
                GGML_ASSERT(slots[j] < k->ne[1]);
                contiguous &= slots[j] == slots[0]+j;
            }
            // Same KCOL=64 layout as FusionGen, but pack only this group
            // from ordinary FP16 GGML K. No FP32 KV temporary.
            for (int off = 0; off < len; off += A::BK) {
                const int bl = std::min(A::BK,len-off);
                auto * kb = K16 + off*D;
                if (contiguous) {
                    const auto * src = reinterpret_cast<const _Float16 *>(kbase + slots[off]*k->nb[1]);
                    for (int d = 0; d < D; ++d) {
                        __riscv_vse16_v_f16m1(kb+d*A::BK,
                            __riscv_vlse16_v_f16m1(src+d,k->nb[1],bl),bl);
                    }
                } else {
                    for (int j = 0; j < bl; ++j) {
                        const char * src = kbase + slots[off+j]*k->nb[1];
                        for (int d = 0; d < D; ++d) {
                            memcpy(kb+d*A::BK+j, src+d*sizeof(_Float16), sizeof(_Float16));
                        }
                    }
                }
            }
            // Direct V load from the original strided FP16 cache whenever
            // the visible rows are consecutive. Only gather irregular rows.
            const _Float16 * vc;
            size_t vstride;
            if (contiguous) {
                vc = reinterpret_cast<const _Float16 *>(vbase + slots[0]*v->nb[1]);
                vstride = v->nb[1]/sizeof(_Float16);
            } else {
                for (int j = 0; j < len; ++j) {
                    memcpy(V16+j*D, vbase+slots[j]*v->nb[1], D*sizeof(_Float16));
                }
                vc = V16;
                vstride = D;
            }
            for (int t = 0; t < T; t += A::tokens) {
                const int nt = std::min(A::tokens,T-t);
                const _Float16 * qp[A::tokens*Hs] = {};
                float * up[A::tokens*Hs] = {}, * mp[A::tokens*Hs] = {}, * sp[A::tokens*Hs] = {};
                const float * masks[A::tokens] = {};
                for (int i = 0; i < nt; ++i) {
                    if (mask) {
                        const auto * src = reinterpret_cast<const _Float16 *>(static_cast<const char *>(mask->data)
                            + (t+i)*mask->nb[1] + ic*sizeof(_Float16));
                        float * dst_mask = mask32+i*P;
                        for (int j = 0; j < len; j += A::BK) {
                            const int bl = std::min(A::BK,len-j);
                            __riscv_vse32_v_f32m2(dst_mask+j,
                                __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(src+j,bl),bl),bl);
                        }
                        masks[i] = dst_mask;
                    }
                    for (int h = 0; h < Hs; ++h) {
                        const int a = i*Hs+h, r = (t+i)*Hs+h;
                        qp[a] = Q+r*D; up[a] = U+r*D; mp[a] = M+r; sp[a] = S+r;
                    }
                }
                A::run<G>(nt,Hs,len,K16,A::BK,vc,vstride,masks,scale,qp,up,mp,sp);
            }
        }
        // Ordinary GGML FP32 attention output; Wo and its quantization
        // remain unmodified. Fully masked rows produce zero.
        for (int t = 0; t < T; ++t) for (int h = 0; h < Hs; ++h) {
            const int r = t*Hs+h;
            auto * out = reinterpret_cast<float *>(static_cast<char *>(dst->data)
                + (h0+h)*dst->nb[1] + t*dst->nb[2]);
            const float inv = S[r] > 0.0f ? 1.0f/S[r] : 0.0f;
            __riscv_vse32_v_f32m2(out,__riscv_vfmul_vf_f32m2(__riscv_vle32_v_f32m2(U+r*D,D),inv,D),D);
        }
    }
}
#endif
