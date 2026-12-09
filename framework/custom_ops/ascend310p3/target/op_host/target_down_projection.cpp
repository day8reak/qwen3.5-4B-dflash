#include "target_down_projection_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>

namespace {
constexpr uint32_t K = 9216, N = 2560;

ge::graphStatus Infer(gert::InferShapeContext* ctx) {
    const auto* scale = ctx->GetInputShape(3);
    auto* out = ctx->GetOutputShape(0);
    if (!scale || scale->GetDimNum() != 1 || !out) return ge::GRAPH_FAILED;
    out->SetDimNum(3);
    out->SetDim(0, 1);
    out->SetDim(1, scale->GetDim(0));
    out->SetDim(2, N);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Types(gert::InferDataTypeContext* ctx) {
    ctx->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tile(gert::TilingContext* ctx) {
    using namespace matmul_tiling;
    if (!ctx->GetAttrs() || !ctx->GetPlatformInfo()) return ge::GRAPH_FAILED;
    for (size_t i=0; i<4; ++i) if (!ctx->GetInputShape(i)) return ge::GRAPH_FAILED;
    const auto& x = ctx->GetInputShape(0)->GetStorageShape();
    const auto& w = ctx->GetInputShape(1)->GetStorageShape();
    const auto& sw = ctx->GetInputShape(2)->GetStorageShape();
    const auto& sr = ctx->GetInputShape(3)->GetStorageShape();
    if (sw.GetDimNum()!=1 || sw.GetDim(0)!=1 || sr.GetDimNum()!=1 || w.GetDimNum()!=2 ||
        w.GetDim(0)!=K || w.GetDim(1)!=N) return ge::GRAPH_FAILED;
    const int rows = sr.GetDim(0);
    if (rows!=16 && rows!=64 && rows!=128 && rows!=256 && rows!=512) return ge::GRAPH_FAILED;
    auto attr = [&](size_t i, int fallback) {
        const auto* v = ctx->GetAttrs()->GetAttrPointer<int64_t>(i);
        return v ? static_cast<int>(*v) : fallback;
    };
    const int schedule=attr(0,0), width=attr(1,128), layout=attr(2,0);
    if (schedule<0 || schedule>2 || layout<0 || layout>4 || width<32 || width>160 ||
        width%16 || N%width || (schedule!=0 && layout>1) || (schedule==0 && layout==1))
        return ge::GRAPH_FAILED;
    if (schedule==2) {
        if (x.GetDimNum()!=4 || x.GetDim(1)!=K/32 || x.GetDim(3)!=32 ||
            x.GetDim(0)*x.GetDim(2)!=rows) return ge::GRAPH_FAILED;
    } else if (x.GetDimNum()!=3 || x.GetDim(0)!=1 || x.GetDim(1)!=rows || x.GetDim(2)!=K) {
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(ctx->GetPlatformInfo());
    uint64_t ub=0,l1=0,l0c=0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB,ub);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1,l1);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C,l0c);
    const uint32_t cores=std::min<uint32_t>(8,platform.GetCoreNumAic());
    if (!cores) return ge::GRAPH_FAILED;
    for (int tm : {128,64,32,16}) {
        if (tm>rows || rows%tm || (schedule==2 && x.GetDim(2)!=tm)) continue;
        uint64_t userL1=(schedule==2 ? tm*K : 0) + (schedule!=0 ? width*K : 0);
        // Two half tiles (Cube result and ND output), row scales and their C0 broadcast.
        uint64_t userUB=4*tm*width + (4+2+32)*rows + 1024;
        if (userL1>=l1 || userUB>=ub || 4u*tm*width>l0c) continue;
        MatmulApiTiling t(platform);
        const auto bFormat = (schedule!=0 || layout==0 || layout==4) ? CubeFormat::NZ : CubeFormat::ND;
        const bool transB = schedule==0 && (layout==0 || layout==3);
        if (t.SetAType(schedule==2 ? TPosition::A1 : TPosition::GM,
                       schedule==2 ? CubeFormat::NZ : CubeFormat::ND, DataType::DT_INT8)!=0 ||
            t.SetBType(schedule==0 ? TPosition::GM : TPosition::B1,bFormat,DataType::DT_INT8,transB)!=0 ||
            t.SetCType(TPosition::VECIN,CubeFormat::NZ,DataType::DT_FLOAT16)!=0 ||
            t.SetDequantType(DequantType::SCALAR)!=0) continue;
        t.SetBiasType(TPosition::GM,CubeFormat::ND,DataType::DT_INT32);
        t.SetBias(false);
        t.SetOrgShape(tm,schedule==0 ? N : width,K);
        t.SetShape(tm,width,K);
        t.SetFixSplit(tm,width,128);
        t.SetBufferSpace(static_cast<int>(l1-userL1),-1,static_cast<int>(ub-userUB));
        optiling::TargetDownProjectionTiling data;
        if (t.GetTiling(data.cube)!=0 || data.cube.get_baseM()!=tm || data.cube.get_baseN()!=width ||
            data.cube.get_singleCoreM()!=tm || data.cube.get_singleCoreN()!=width ||
            data.cube.get_singleCoreK()!=K) continue;
        SysTilingTempBufSize tmp{};
        if (MatmulGetTmpBufSize(data.cube,tmp)!=0 || tmp.ubSize<0 ||
            tmp.l1Size>static_cast<int64_t>(l1-userL1)) continue;
        const uint32_t local=(static_cast<uint32_t>(tmp.ubSize)+31)/32*32;
        if (userUB+local>ub) continue;
        data.set_rows(rows); data.set_tileM(tm); data.set_tileN(width);
        data.set_layout(layout); data.set_schedule(schedule); data.set_cores(cores); data.set_scratch(local);
        auto* raw=ctx->GetRawTilingData();
        auto* work=ctx->GetWorkspaceSizes(1);
        if (!raw || raw->GetCapacity()<data.GetDataSize() || !work) return ge::GRAPH_FAILED;
        work[0]=platform.GetLibApiWorkSpaceSize();
        data.SaveToBuffer(raw->GetData(),raw->GetCapacity());
        raw->SetDataSize(data.GetDataSize());
        ctx->SetBlockDim(cores); ctx->SetTilingKey(1);
        return ge::GRAPH_SUCCESS;
    }
    return ge::GRAPH_FAILED;
}
}

namespace ops {
class TargetDownProjection : public OpDef {
public:
    explicit TargetDownProjection(const char* name) : OpDef(name) {
        for (const char* p : {"x","weight"})
            this->Input(p).ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        for (const char* p : {"weight_scale","row_scale"})
            this->Input(p).ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("schedule").AttrType(OPTIONAL).Int(0);
        this->Attr("tile_n").AttrType(OPTIONAL).Int(128);
        this->Attr("weight_layout").AttrType(OPTIONAL).Int(0);
        this->SetInferShape(Infer).SetInferDataType(Types);
        this->AICore().SetTiling(Tile);
        this->AICore().AddConfig("ascend310p");
    }
};
OP_ADD(TargetDownProjection);
}
