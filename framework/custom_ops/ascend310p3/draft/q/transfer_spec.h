#pragma once
#include <cstdint>
#define DFLASH_KV_INPUT 0
namespace transfer_panel {
constexpr uint32_t RowsCount=16, K=2560, N=4096, Columns=128, Group=128;
constexpr uint32_t PanelK=2560, ChunkK=2560, BaseKValue=128, ChunkN=16;
constexpr uint32_t Panels=K/PanelK, Tiles=N/Columns, Groups=PanelK/Group;
constexpr uint32_t Parts=PanelK/ChunkK, ChunksPerStripe=Parts, GroupsPerPart=ChunkK/Group;
constexpr uint32_t Pieces=Columns/16*Parts, Elements=ChunkK*16, Stripe=Elements;
constexpr uint32_t RawBanks=1, W16Banks=2, RawPieces=1;
constexpr uint32_t CodeBytes=RawPieces*Elements, ScaleBytes=2*Groups*Columns;
constexpr uint32_t WeightBytes=2*W16Banks*Elements, UserBytes=CodeBytes+ScaleBytes+WeightBytes+8192;
constexpr bool StreamA=false;
template<uint32_t M> struct Activation {
    static constexpr bool Whole=true;
    static constexpr uint32_t LocalK=Whole ? K : PanelK;
};
constexpr uint32_t BaseK(uint32_t) { return BaseKValue; }
constexpr uint32_t ResidentL1(uint32_t m) { return 2*(m*Activation<RowsCount>::LocalK+Columns*PanelK); }
static_assert(K%PanelK==0 && PanelK%ChunkK==0 && ChunkK%Group==0 && Pieces%RawPieces==0, "complete groups");
}
