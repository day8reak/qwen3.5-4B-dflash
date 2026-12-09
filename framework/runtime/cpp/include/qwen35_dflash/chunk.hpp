#pragma once

#include <filesystem>
#include <map>
#include <memory>
#include <utility>

#include "qwen35_dflash/generation.hpp"

namespace qwen35::dflash {

struct TensorSpec {
  std::string name;
  std::string dtype;
  std::vector<std::int64_t> shape;
  std::size_t bytes() const;
};
struct ChunkGraph {
  std::string name;
  std::filesystem::path model;
  std::string sha256;
  std::filesystem::path static_model64;
  std::string static_sha25664;
  std::size_t static_rows = 0;
  std::vector<TensorSpec> inputs, outputs;
  struct Constant { std::filesystem::path path; std::string sha256; std::size_t bytes; };
  std::map<std::string, Constant> constants;
  std::map<std::string, Constant> external_weights;
};
struct ChunkPlan {
  std::string abi = "qwen35-dflash-chunk-v4";
  std::string draft_policy = "single_draft16_64_gears";
  std::size_t capacity = 0;
  std::int64_t vocabulary = 0;
  std::map<std::string, ChunkGraph> graphs;
  bool all_prefills_resident = false;
};
ChunkPlan ReadChunkPlan(const std::filesystem::path& path,
                        const std::string& mode = "paired");
bool IsVerifyDiscardState(const std::string& name);

// The same scheduler is exercised by host fixtures and the real AscendCL path.
class ChunkExecutor : public GraphExecutor {
 public:
  virtual std::string abi_id() const { return "qwen35-dflash-chunk-v4"; }
  virtual std::string draft_prefill_policy() const { return "single_draft16_64_gears"; }
  virtual std::size_t om_count() const { return 4; }
  virtual std::size_t resident_om_count() const { return om_count(); }
  virtual bool has_context_only_prefill() const { return false; }
  virtual bool has_separate_prefill_head() const { return false; }
  virtual bool has_target_prefill128() const { return false; }
  virtual bool has_target_prefill256() const { return false; }
  virtual bool has_target_prefill512() const { return false; }
  std::size_t draft_width() const noexcept override { return 15; }
  const GraphOutputs& Execute(const std::vector<std::int64_t>&,
                              std::int64_t) override;
  virtual std::int64_t vocabulary_size() const noexcept = 0;
  virtual void Reset(std::int64_t pad) = 0;
  virtual void Abort() noexcept = 0;
  virtual std::int64_t Prefill(const std::vector<std::int64_t>& ids,
                               bool draft) = 0;
  virtual std::vector<std::int64_t> Propose(std::int64_t anchor,
                                           std::size_t proposal_count) = 0;
  virtual std::vector<std::int64_t> Verify(
      const std::vector<std::int64_t>& block) = 0;
  virtual void Commit(std::size_t rows) = 0;
  virtual std::int64_t Decode(std::int64_t anchor) = 0;
  virtual bool HasOrdinaryDecode() const noexcept { return false; }
  virtual std::size_t graph_calls() const noexcept = 0;
  virtual const std::map<std::string, std::vector<double>>& stage_ms()
      const = 0;
};
GenerationMeasurement GenerateChunk(ChunkExecutor&,
                                    const std::vector<std::int64_t>&,
                                    GenerationMode, const GenerationOptions&);

class AclChunkExecutor final : public ChunkExecutor {
 public:
  enum class WorkspacePages { kPlanDefault, kHugeFirst, kNormalOnly };
  explicit AclChunkExecutor(const std::filesystem::path& plan,
                            int device_id = 0,
                            const std::string& mode = "paired",
                            bool share_workspace = true);
  AclChunkExecutor(const std::filesystem::path& plan, int device_id,
                   const std::string& mode, bool share_workspace, WorkspacePages pages,
                   const std::vector<std::size_t>& batch_lengths = {});
  ~AclChunkExecutor() override;
  void Close();
  void UnloadModels();
  void LoadMode(const std::string& mode);
  void Synchronize();
  void SamplePromptMemory(const std::string& prompt) const;
  void StartDraftHeadCapture(const std::filesystem::path& directory);
  std::string CheckPrefillPrefix(const std::vector<std::int64_t>& ids, std::int64_t pad);
  // Diagnostic only: snapshot OM inputs before a Draft capture window.
  std::map<std::string, std::string> DraftInputHashes(std::int64_t anchor,
                                                    std::size_t proposal_count);
  // Temporary diagnostic: frozen inputs, no Draft output publication, no msprof.
  // Returns {stable_valid_tokens_and_logical_KV_and_readonly_inputs, JSON report}.
  std::pair<bool, std::string> DebugDraftReplay(
      const std::vector<std::int64_t>& prompt, std::int64_t pad,
      std::size_t proposal_count, std::size_t repetitions,
      const std::filesystem::path& output_directory,
      const std::filesystem::path& input_directory = {});
  std::size_t sequence_length() const noexcept override;
  std::string abi_id() const override;
  std::string draft_prefill_policy() const override;
  std::size_t om_count() const override;
  std::size_t resident_om_count() const override;
  bool has_context_only_prefill() const override;
  bool has_separate_prefill_head() const override;
  bool has_target_prefill128() const override;
  bool has_target_prefill256() const override;
  bool has_target_prefill512() const override;
  std::int64_t vocabulary_size() const noexcept override;
  void Reset(std::int64_t) override;
  void Abort() noexcept override;
  std::int64_t Prefill(const std::vector<std::int64_t>&, bool) override;
  std::vector<std::int64_t> Propose(std::int64_t, std::size_t) override;
  std::vector<std::int64_t> Verify(const std::vector<std::int64_t>&) override;
  void Commit(std::size_t) override;
  std::int64_t Decode(std::int64_t) override;
  bool HasOrdinaryDecode() const noexcept override;
  std::size_t graph_calls() const noexcept override;
  const std::map<std::string, std::vector<double>>& stage_ms() const override;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace qwen35::dflash
