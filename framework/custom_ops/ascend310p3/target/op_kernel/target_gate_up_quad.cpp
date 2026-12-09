#include "kernel_operator.h"
#include "lib/matmul_intf.h"

using namespace AscendC;

namespace {
constexpr uint32_t Rows=256, M=128, K=2560, N=9216, PackedN=128, C0=16;

template <class Tiling>
__aicore__ inline void Project(GM_ADDR x, GM_ADDR weights, GM_ADDR rowScale, GM_ADDR gateScale,
                               GM_ADDR upScale, GM_ADDR gate, GM_ADDR up, Tiling& t) {
    using A=MatmulType<TPosition::A1,CubeFormat::NZ,int8_t>;
    using B=MatmulType<TPosition::B1,CubeFormat::NZ,int8_t>;
    using C=MatmulType<TPosition::VECIN,CubeFormat::NZ,half>;
    using Bias=MatmulType<TPosition::GM,CubeFormat::ND,int32_t>;
    Matmul<A,B,C,Bias> mm;
    TPipe pipe;
    const uint32_t width=t.tileN, elems=M*width, tiles=2*N/width, id=GetBlockIdx();
    if (id>=t.cores) return;
    const uint32_t begin=tiles*id/t.cores, end=tiles*(id+1)/t.cores;
    GlobalTensor<int8_t> act, packed;
    GlobalTensor<float> sr, sg, su;
    GlobalTensor<half> gateGm, upGm;
    act.SetGlobalBuffer((__gm__ int8_t*)x,Rows*K);
    packed.SetGlobalBuffer((__gm__ int8_t*)weights,2*N*K);
    sr.SetGlobalBuffer((__gm__ float*)rowScale,Rows);
    sg.SetGlobalBuffer((__gm__ float*)gateScale,1);
    su.SetGlobalBuffer((__gm__ float*)upScale,1);
    gateGm.SetGlobalBuffer((__gm__ half*)gate,Rows*N);
    upGm.SetGlobalBuffer((__gm__ half*)up,Rows*N);

    TQue<TPosition::A1,1> aQueue;
    TQue<TPosition::B1,1> bQueue;
    TQue<TPosition::VECIN,1> accQueue;
    TQue<TPosition::VECOUT,1> outQueue;
    TBuf<TPosition::VECCALC> rounded, scales, halfScales, scratch;
    pipe.InitBuffer(aQueue,1,Rows*K);
    pipe.InitBuffer(bQueue,1,K*width);
    pipe.InitBuffer(accQueue,1,elems*sizeof(half));
    pipe.InitBuffer(rounded,elems*sizeof(half));
    pipe.InitBuffer(outQueue,1,elems*sizeof(half));
    pipe.InitBuffer(scales,Rows*(1+C0)*sizeof(float));
    pipe.InitBuffer(halfScales,Rows*C0*sizeof(half));
    if (t.localBytes) pipe.InitBuffer(scratch,t.localBytes);
    REGIST_MATMUL_OBJ(&pipe,GetSysWorkSpacePtr(),mm,&t.cube);
    if (t.localBytes) mm.SetLocalWorkspace(scratch.Get<uint8_t>());

    // GE supplies [K/32,256,32]. Place two independently addressable M128 A1 tiles in L1.
    auto a=aQueue.AllocTensor<int8_t>();
    DataCopyParams splitA{static_cast<uint16_t>(K/32),M,M,0};
    for (uint32_t h=0; h<2; ++h) DataCopy(a[h*M*K],act[h*M*32],splitA);
    aQueue.EnQue(a);
    a=aQueue.DeQue<int8_t>();
    auto s=scales.Get<float>();
    DataCopy(s,sr,Rows);
    const auto ready=static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(ready); WaitFlag<HardEvent::MTE2_S>(ready);
    auto broadcast=s[Rows];
    for (uint32_t r=0; r<Rows; ++r) Duplicate(broadcast[r*C0],s.GetValue(r),C0);
    PipeBarrier<PIPE_V>();
    auto rowHalf=halfScales.Get<half>();
    Cast(rowHalf,broadcast,RoundMode::CAST_NONE,Rows*C0);
    PipeBarrier<PIPE_V>();
    const float gateWeight=sg.GetValue(0), upWeight=su.GetValue(0);

    for (uint32_t tile=begin; tile<end; ++tile) {
        const bool isGate=tile<N/width;
        union { float value; uint32_t bits; } scale;
        scale.value=isGate ? gateWeight : upWeight;
        const uint32_t physicalPanel=tile/(PackedN/width), within=tile%(PackedN/width);
        auto b=bQueue.AllocTensor<int8_t>();
        if (width==PackedN) {
            DataCopy(b,packed[physicalPanel*K*PackedN],K*PackedN);
        } else {
            DataCopyParams narrowB{K/32,static_cast<uint16_t>(width),static_cast<uint16_t>(PackedN-width),0};
            DataCopy(b,packed[physicalPanel*K*PackedN+within*width*32],narrowB);
        }
        bQueue.EnQue(b);
        b=bQueue.DeQue<int8_t>();
        // Both Cube calls use this same B1 payload before the buffer can be reused.
        for (uint32_t h=0; h<2; ++h) {
            mm.SetQuantScalar(static_cast<uint64_t>(scale.bits & 0xffffe000u) | (uint64_t(1)<<46));
            auto subA=a[h*M*K];
            mm.SetTensorA(subA);
            mm.SetTensorB(b);
            auto acc=accQueue.AllocTensor<half>();
            while (mm.template Iterate<true>()) mm.template GetTensorC<true>(acc);
            mm.End();
            PipeBarrier<PIPE_ALL>();
            auto scaled=rounded.Get<half>();
            for (uint32_t offset=0; offset<elems; offset+=M*C0)
                Mul(scaled[offset],acc[offset],rowHalf[h*M*C0],M*C0);
            PipeBarrier<PIPE_V>();
            accQueue.FreeTensor(acc);
            auto dense=outQueue.AllocTensor<half>();
            DataCopyParams reorder{M,1,0,static_cast<uint16_t>(width/C0-1)};
            for (uint32_t col=0; col<width; col+=C0) DataCopy(dense[col],scaled[col*M],reorder);
            outQueue.EnQue(dense);
            dense=outQueue.DeQue<half>();
            DataCopyParams store{M,static_cast<uint16_t>(width/C0),0,static_cast<uint16_t>((N-width)/C0)};
            const uint32_t start=h*M*N+(tile%(N/width))*width;
            if (isGate) DataCopy(gateGm[start],dense,store);
            else DataCopy(upGm[start],dense,store);
            outQueue.FreeTensor(dense);
        }
        bQueue.FreeTensor(b);
    }
    aQueue.FreeTensor(a);
}
}

extern "C" __global__ __aicore__ void target_gate_up_quad(GM_ADDR x, GM_ADDR panels, GM_ADDR rowScale,
    GM_ADDR gateScale, GM_ADDR upScale, GM_ADDR gate, GM_ADDR up, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(t,tiling);
    Project(x,panels,rowScale,gateScale,upScale,gate,up,t);
}
