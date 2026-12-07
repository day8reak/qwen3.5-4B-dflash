#include "target_gate_up_stream_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstdio>

namespace {
constexpr uint32_t Rows=512, M=128, K=2560, N=9216, PackedN=128;
struct Schedule { uint32_t width, panels; };

ge::graphStatus Infer(gert::InferShapeContext* ctx) {
    for (size_t i=0; i<2; ++i) {
        auto* y=ctx->GetOutputShape(i);
        if (!y) return ge::GRAPH_FAILED;
        y->SetDimNum(3);
        y->SetDim(0,1); y->SetDim(1,Rows); y->SetDim(2,N);
    }
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Types(gert::InferDataTypeContext* ctx) {
    ctx->SetOutputDataType(0,ge::DT_FLOAT16);
    ctx->SetOutputDataType(1,ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Tile(gert::TilingContext* ctx) {
    using namespace matmul_tiling;
    if (!ctx->GetPlatformInfo()) return ge::GRAPH_FAILED;
    for (size_t i=0; i<5; ++i) if (!ctx->GetInputShape(i)) return ge::GRAPH_FAILED;
    const auto& x=ctx->GetInputShape(0)->GetStorageShape();
    const auto& b=ctx->GetInputShape(1)->GetStorageShape();
    if (x.GetDimNum()!=4 || x.GetDim(0)!=Rows/M || x.GetDim(1)!=K/32 || x.GetDim(2)!=M || x.GetDim(3)!=32 ||
        b.GetDimNum()!=5 || b.GetDim(0)!=2*N/PackedN || b.GetDim(1)!=PackedN/32 ||
        b.GetDim(2)!=K/16 || b.GetDim(3)!=16 || b.GetDim(4)!=32) return ge::GRAPH_FAILED;
    for (size_t i=2; i<5; ++i) {
        const auto& s=ctx->GetInputShape(i)->GetStorageShape();
        if (s.GetDimNum()!=1 || s.GetDim(0)!=(i==2 ? Rows : 1)) return ge::GRAPH_FAILED;
    }
    auto platform=platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo());
    uint64_t ub=0,l1=0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB,ub);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1,l1);
    const uint32_t cores=std::min<uint32_t>(8,platform.GetCoreNumAic());
    if (!cores) return ge::GRAPH_FAILED;
    // Keep one A slab and as many adjacent B columns as will actually fit
    // alongside the SDK scratch. All schedules consume the same N128 payload.
    constexpr Schedule schedules[]={{128,2},{64,4},{128,1},{64,2},{64,1}};
    for (const auto& s:schedules) {
        const uint32_t width=s.width;
        const uint32_t userL1=(M + width*s.panels)*K;
        const uint32_t userUB=6*M*width + Rows*(4+6*16) + 1024;
        if (l1<=userL1 || ub<=userUB) continue;
        const int sdkL1=static_cast<int>(std::min<uint64_t>(l1-userL1,128*1024));
        optiling::TargetGateUpStreamTiling data;
        MatmulApiTiling t(platform);
        t.SetAType(TPosition::A1,CubeFormat::NZ,DataType::DT_INT8);
        t.SetBType(TPosition::B1,CubeFormat::NZ,DataType::DT_INT8);
        t.SetCType(TPosition::VECIN,CubeFormat::NZ,DataType::DT_FLOAT16);
        t.SetDequantType(DequantType::SCALAR);
        t.SetBiasType(TPosition::GM,CubeFormat::ND,DataType::DT_INT32);
        t.SetBias(false);
        t.SetOrgShape(M,width,K); t.SetShape(M,width,K); t.SetFixSplit(M,width,128);
        t.SetBufferSpace(sdkL1,-1,static_cast<int>(ub-userUB));
        if (t.GetTiling(data.cube)!=0 || data.cube.get_baseM()!=M || data.cube.get_baseN()!=width ||
            data.cube.get_singleCoreK()!=K) continue;
        SysTilingTempBufSize tmp{};
        if (MatmulGetTmpBufSize(data.cube,tmp)!=0 || tmp.ubSize<0 || tmp.l1Size<0 || tmp.l1Size>sdkL1) continue;
        const uint32_t temp=(static_cast<uint32_t>(tmp.ubSize)+31)/32*32;
        if (userUB+temp>ub) continue;
        data.set_localBytes(temp); data.set_tileN(width); data.set_panelsPerGroup(s.panels); data.set_cores(cores);
        auto* raw=ctx->GetRawTilingData(); auto* work=ctx->GetWorkspaceSizes(1);
        if (!raw || !work || raw->GetCapacity()<data.GetDataSize()) return ge::GRAPH_FAILED;
        work[0]=platform.GetLibApiWorkSpaceSize();
        data.SaveToBuffer(raw->GetData(),raw->GetCapacity());
        raw->SetDataSize(data.GetDataSize());
        ctx->SetBlockDim(cores); ctx->SetTilingKey(1);
        std::fprintf(stderr,"TargetGateUpStream M512 tileN=%u panelsPerGroup=%u localBytes=%u\n",width,s.panels,temp);
        return ge::GRAPH_SUCCESS;
    }
    return ge::GRAPH_FAILED;
}
}
namespace ops {
class TargetGateUpStream : public OpDef {
public:
    explicit TargetGateUpStream(const char* name): OpDef(name) {
        for (const char* p:{"x","panels"})
            this->Input(p).ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        for (const char* p:{"row_scale","gate_scale","up_scale"})
            this->Input(p).ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        for (const char* p:{"gate","up"})
            this->Output(p).ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(Infer).SetInferDataType(Types);
        this->AICore().SetTiling(Tile); this->AICore().AddConfig("ascend310p");
    }
};
OP_ADD(TargetGateUpStream);
}
