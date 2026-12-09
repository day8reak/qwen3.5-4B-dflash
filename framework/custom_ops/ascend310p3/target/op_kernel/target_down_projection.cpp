#include "kernel_operator.h"
#include "lib/matmul_intf.h"

using namespace AscendC;
namespace {
constexpr uint32_t K=9216, N=2560, C0=16;

template<class MM, class AView, class BView>
__aicore__ inline void Tile(MM& mm, AView a, BView b, bool transposed, uint64_t scale,
                           LocalTensor<half> rowBroadcast, TQue<TPosition::VECIN,1>& cubeQueue,
                           TQue<TPosition::VECOUT,1>& outQueue, GlobalTensor<half>& y,
                           uint32_t row, uint32_t col, uint32_t tm, uint32_t tn) {
    mm.SetTensorA(a);
    mm.SetTensorB(b,transposed);
    mm.SetQuantScalar(scale);
    auto tile=cubeQueue.AllocTensor<half>();
    // One Cube result after the full INT32 reduction over K. Both public
    // rounding points are preserved: scalar Cube dequant, then FP16 row scaling.
    while (mm.template Iterate<true>()) mm.template GetTensorC<true>(tile);
    mm.End();
    PipeBarrier<PIPE_ALL>();
    for (uint32_t off=0; off<tm*tn; off+=tm*C0)
        Mul(tile[off],tile[off],rowBroadcast[row*C0],tm*C0);
    PipeBarrier<PIPE_V>();
    auto dense=outQueue.AllocTensor<half>();
    DataCopyParams reorder{static_cast<uint16_t>(tm),1,0,static_cast<uint16_t>(tn/C0-1)};
    for (uint32_t n=0; n<tn; n+=C0) DataCopy(dense[n],tile[n*tm],reorder);
    outQueue.EnQue(dense);
    dense=outQueue.DeQue<half>();
    cubeQueue.FreeTensor(tile);
    DataCopyParams store{static_cast<uint16_t>(tm),static_cast<uint16_t>(tn/C0),0,
                         static_cast<uint16_t>((N-tn)/C0)};
    DataCopy(y[row*N+col],dense,store);
    outQueue.FreeTensor(dense);
}

template<int Schedule,int Layout,class Tiling>
__aicore__ inline void Project(GM_ADDR x,GM_ADDR w,GM_ADDR sw,GM_ADDR sr,GM_ADDR output,Tiling& t) {
    constexpr bool packedA=Schedule==2;
    constexpr bool residentB=Schedule!=0;
    constexpr bool transB=!residentB && (Layout==0 || Layout==3);
    using A=MatmulType<packedA ? TPosition::A1 : TPosition::GM,
                       packedA ? CubeFormat::NZ : CubeFormat::ND,int8_t>;
    using B=MatmulType<residentB ? TPosition::B1 : TPosition::GM,
                       (residentB || Layout==0 || Layout==4) ? CubeFormat::NZ : CubeFormat::ND,int8_t,transB>;
    using C=MatmulType<TPosition::VECIN,CubeFormat::NZ,half>;
    using Bias=MatmulType<TPosition::GM,CubeFormat::ND,int32_t>;
    Matmul<A,B,C,Bias> mm;
    TPipe pipe;
    const uint32_t core=GetBlockIdx(), tm=t.tileM, tn=t.tileN, rows=t.rows;
    if (core>=t.cores) return;
    GlobalTensor<int8_t> acts, weights;
    GlobalTensor<float> rowScales, weightScale;
    GlobalTensor<half> y;
    acts.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x),rows*K);
    weights.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(w),K*N);
    rowScales.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sr),rows);
    weightScale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sw),1);
    y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(output),rows*N);
    TQue<TPosition::A1,1> aQueue;
    TQue<TPosition::B1,1> bQueue;
    TQue<TPosition::VECIN,1> cubeQueue;
    TQue<TPosition::VECOUT,1> outQueue;
    TBuf<TPosition::VECCALC> scalars, halves, broadcast, scratch;
    if constexpr (packedA) pipe.InitBuffer(aQueue,1,tm*K);
    if constexpr (residentB) pipe.InitBuffer(bQueue,1,tn*K);
    pipe.InitBuffer(cubeQueue,1,tm*tn*sizeof(half));
    pipe.InitBuffer(outQueue,1,tm*tn*sizeof(half));
    pipe.InitBuffer(scalars,rows*sizeof(float));
    pipe.InitBuffer(halves,rows*sizeof(half));
    pipe.InitBuffer(broadcast,rows*C0*sizeof(half));
    if (t.scratch) pipe.InitBuffer(scratch,t.scratch);
    REGIST_MATMUL_OBJ(&pipe,GetSysWorkSpacePtr(),mm,&t.cube);
    if (t.scratch) mm.SetLocalWorkspace(scratch.Get<uint8_t>());
    auto scales=scalars.Get<float>();
    auto rowHalf=halves.Get<half>();
    auto rowBroadcast=broadcast.Get<half>();
    DataCopy(scales,rowScales,rows);
    const auto ready=static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(ready); WaitFlag<HardEvent::MTE2_V>(ready);
    Cast(rowHalf,scales,RoundMode::CAST_NONE,rows);
    PipeBarrier<PIPE_V>();
    Brcb(rowBroadcast,rowHalf,static_cast<uint8_t>(rows/8),{1,8});
    PipeBarrier<PIPE_V>();
    union { float value; uint32_t bits; } scale;
    scale.value=weightScale.GetValue(0);
    const uint64_t packedScale=uint64_t(scale.bits & 0xffffe000u) | (uint64_t(1)<<46);
    const uint32_t slabs=rows/tm, panels=N/tn;
    if constexpr (!residentB) {
        // The SDK streams K in tiles. OrgN is the original column stride, so
        // an offset into the receiver's existing weight is sufficient.
        for (uint32_t i=core; i<slabs*panels; i+=t.cores) {
            const uint32_t col=(i/slabs)*tn, row=(i%slabs)*tm;
            const uint32_t offset=Layout==0 ? col*32 : Layout==2 ? col : col*K;
            Tile(mm,acts[row*K],weights[offset],transB,packedScale,rowBroadcast,
                 cubeQueue,outQueue,y,row,col,tm,tn);
        }
    } else {
        LocalTensor<int8_t> a;
        int cachedSlab=-1;
        for (uint32_t i=core; i<panels; i+=t.cores) {
            const uint32_t col=i*tn;
            auto b=bQueue.AllocTensor<int8_t>();
            if constexpr (Layout==0) {
                // Global [K/32,N/16,16,32] to a compact full-K B1 panel.
                DataCopyParams read{K/32,static_cast<uint16_t>(tn),static_cast<uint16_t>(N-tn),0};
                DataCopy(b,weights[col*32],read);
            } else {
                // Global [N/16,K/32,16,32] has contiguous K per C0 group.
                DataCopyParams read{K/32,16,0,static_cast<uint16_t>(tn-16)};
                for (uint32_t j=0; j<tn; j+=16) DataCopy(b[j*32],weights[(col+j)*K],read);
            }
            bQueue.EnQue(b); b=bQueue.DeQue<int8_t>();
            for (uint32_t s=0; s<slabs; ++s) {
                const uint32_t slab=((i/t.cores)%2) ? slabs-1-s : s;
                const uint32_t row=slab*tm;
                if constexpr (packedA) {
                    if (cachedSlab!=static_cast<int>(slab)) {
                        if (cachedSlab>=0) aQueue.FreeTensor(a);
                        a=aQueue.AllocTensor<int8_t>();
                        DataCopy(a,acts[row*K],tm*K);
                        aQueue.EnQue(a); a=aQueue.DeQue<int8_t>();
                        cachedSlab=static_cast<int>(slab);
                    }
                    Tile(mm,a,b,false,packedScale,rowBroadcast,cubeQueue,outQueue,y,row,col,tm,tn);
                } else {
                    Tile(mm,acts[row*K],b,false,packedScale,rowBroadcast,cubeQueue,outQueue,y,row,col,tm,tn);
                }
            }
            bQueue.FreeTensor(b);
        }
        if constexpr (packedA) { if (cachedSlab>=0) aQueue.FreeTensor(a); }
    }
}
}

extern "C" __global__ __aicore__ void target_down_projection(GM_ADDR x,GM_ADDR weight,GM_ADDR weightScale,
    GM_ADDR rowScale,GM_ADDR y,GM_ADDR workspace,GM_ADDR tiling) {
    GET_TILING_DATA(t,tiling);
    if (t.schedule==0) {
        if (t.layout==0) Project<0,0>(x,weight,weightScale,rowScale,y,t);
        else if (t.layout==2) Project<0,2>(x,weight,weightScale,rowScale,y,t);
        else if (t.layout==3) Project<0,3>(x,weight,weightScale,rowScale,y,t);
        else if (t.layout==4) Project<0,4>(x,weight,weightScale,rowScale,y,t);
    } else if (t.schedule==1) {
        if (t.layout==0) Project<1,0>(x,weight,weightScale,rowScale,y,t);
        else Project<1,1>(x,weight,weightScale,rowScale,y,t);
    } else {
        if (t.layout==0) Project<2,0>(x,weight,weightScale,rowScale,y,t);
        else Project<2,1>(x,weight,weightScale,rowScale,y,t);
    }
}
