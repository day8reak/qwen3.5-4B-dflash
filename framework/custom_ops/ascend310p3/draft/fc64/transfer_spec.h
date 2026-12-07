#pragma once
#include <cstdint>
#define DFLASH_KV_INPUT 2
namespace transfer_panel {
constexpr uint32_t RowsCount=64, K=12800, N=2560, Columns=160, Group=128;
constexpr uint32_t PanelK=1280, ChunkK=1280, BaseKValue=80, ChunkN=16;
constexpr uint32_t Panels=K/PanelK, Tiles=N/Columns, Groups=PanelK/Group;
constexpr uint32_t Parts=PanelK/ChunkK, ChunksPerStripe=Parts, GroupsPerPart=ChunkK/Group;
constexpr uint32_t Pieces=Columns/16*Parts, Elements=ChunkK*16, Stripe=Elements;
constexpr uint32_t RawBanks=1, W16Banks=2, RawPieces=2;
constexpr uint32_t CodeBytes=RawPieces*Elements, ScaleBytes=2*Groups*Columns;
constexpr uint32_t WeightBytes=2*W16Banks*Elements, UserBytes=CodeBytes+ScaleBytes+WeightBytes+8192;
constexpr bool StreamA=false;
template<uint32_t M> struct Activation {
    static constexpr bool Whole=false;
    static constexpr uint32_t LocalK=Whole ? K : PanelK;
};
constexpr uint32_t BaseK(uint32_t) { return BaseKValue; }
constexpr uint32_t ResidentL1(uint32_t m) { return 2*(m*Activation<RowsCount>::LocalK+Columns*PanelK); }
static_assert(K%PanelK==0 && PanelK%ChunkK==0 && ChunkK%Group==0 && Pieces%RawPieces==0, "complete groups");
}
