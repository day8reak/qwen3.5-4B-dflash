#include "qwen35_dflash/chunk.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <limits>
#include <set>
#include <stdexcept>

#include "qwen35_dflash/sha256.hpp"

namespace qwen35::dflash {
namespace {
void Require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}
using Clock = std::chrono::steady_clock;
double Ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

void ValidateVerifyDiscardOutputs(const ChunkGraph& graph, bool mtp) {
  std::vector<TensorSpec> expected;
  for (const auto& spec : graph.inputs) {
    Require(!IsVerifyDiscardState(spec.name),
            "verify discard state must never be an OM input");
    const std::string suffix = "_recurrent";
    if (!mtp && graph.name == "target_verify" && spec.name.size() > suffix.size() + 1 &&
        spec.name[0] == 't' && spec.name[1] >= '0' && spec.name[1] <= '9' &&
        spec.name.compare(spec.name.size() - suffix.size(), suffix.size(), suffix) == 0)
      expected.push_back({"verify_discard_" + spec.name, "float32", spec.shape});
  }
  const auto count = static_cast<std::size_t>(std::count_if(
      graph.outputs.begin(), graph.outputs.end(),
      [](const auto& spec) { return IsVerifyDiscardState(spec.name); }));
  Require(count == expected.size() &&
              (mtp || graph.name != "target_verify" || count > 0),
          "verify discard output count differs from recurrent layer count");
  // Discard buffers follow all committed states, in the same linear-layer order.
  for (std::size_t i = 0; i < expected.size(); ++i) {
    const auto& actual = graph.outputs[graph.outputs.size() - expected.size() + i];
    Require(actual.name == expected[i].name && actual.dtype == expected[i].dtype &&
                actual.shape == expected[i].shape,
            "verify discard output name/order/dtype/shape differs from raw FP32 state");
  }
}
void ValidateContextPrefill(const ChunkGraph& context, const ChunkGraph& draft) {
  const auto same = [](const TensorSpec& a, const TensorSpec& b) {
    return a.name == b.name && a.dtype == b.dtype && a.shape == b.shape;
  };
  const bool capture = !draft.outputs.empty() && draft.outputs.back().name == "draft_head_hidden";
  if (capture) {
    const auto& h = draft.outputs.back();
    Require(h.dtype == "float16" && h.shape.size() == 2 && h.shape[0] == 15 && h.shape[1] > 0,
            "invalid diagnostic Draft Head output");
  }
  const auto public_outputs = draft.outputs.size() - static_cast<std::size_t>(capture);
  Require(!draft.static_model64.empty() && draft.inputs.size() >= 7 &&
              draft.inputs.size() == public_outputs + 4 &&
              draft.inputs[0].name == "features" && draft.inputs[0].shape.size() == 3 &&
              draft.inputs[0].shape[1] == 64 && draft.inputs[1].name == "start_position" &&
              draft.inputs[2].name == "valid_rows" && draft.inputs[3].name == "anchor" &&
              draft.inputs[4].name == "proposal_count" && draft.outputs[0].name == "draft_top1",
          "context-only Prefill needs the static Draft feature, controls and KV ABI");
  Require(context.inputs.size() == draft.inputs.size() - 2 &&
              context.outputs.size() == public_outputs - 1 &&
              std::equal(context.inputs.begin(), context.inputs.begin() + 3, draft.inputs.begin(), same) &&
              std::equal(context.inputs.begin() + 3, context.inputs.end(), draft.inputs.begin() + 5, same) &&
              std::equal(context.outputs.begin(), context.outputs.end(), draft.outputs.begin() + 1, same) &&
              std::equal(context.outputs.begin(), context.outputs.end(), context.inputs.begin() + 3, same),
          "context-only Prefill feature or ordered KV ports differ from the full Draft");
}

void ValidateWidePrefill(const ChunkGraph& normal, const ChunkGraph& wide, std::size_t pages) {
  Require(normal.inputs.size() == wide.inputs.size() && normal.outputs.size() >= 2 &&
              wide.outputs.size() == normal.outputs.size() + pages - 1 &&
              normal.inputs.front().name == "input_ids" &&
              normal.inputs.front().shape == std::vector<std::int64_t>{1, 64} &&
              normal.outputs[1].name == "features" && normal.outputs[1].dtype == "float16" &&
              normal.outputs[1].shape.size() == 3 && normal.outputs[1].shape[1] == 64,
          "invalid wide Prefill interface");
  const auto same = [](const TensorSpec& a, const TensorSpec& b) {
    return a.name == b.name && a.dtype == b.dtype && a.shape == b.shape;
  };
  auto ids = normal.inputs.front();
  ids.shape[1] = 64 * pages;
  for (std::size_t p = 1; p < pages; ++p) {
    auto feature = normal.outputs[1];
    feature.name = "features_next" + std::to_string(64 * p);
    Require(same(feature, wide.outputs[normal.outputs.size() + p - 1]), "incorrect Prefill feature page ABI");
  }
  Require(same(ids, wide.inputs.front()) &&
              std::equal(normal.inputs.begin() + 1, normal.inputs.end(), wide.inputs.begin() + 1, same) &&
              std::equal(normal.outputs.begin(), normal.outputs.end(), wide.outputs.begin(), same),
          "wide Prefill controls or states differ from M64");
}
}  // namespace

bool IsVerifyDiscardState(const std::string& name) {
  return name.rfind("verify_discard_", 0) == 0;
}

std::size_t TensorSpec::bytes() const {
  std::size_t size = dtype == "float16" || dtype == "int16" ? 2
                     : dtype == "int8" || dtype == "uint8" ? 1
                     : dtype == "float32"                   ? 4
                     : dtype == "int64"                     ? 8
                                                            : 0;
  Require(size != 0 && !shape.empty() && shape.size() <= 8,
          "invalid tensor dtype/rank");
  for (auto dim : shape) {
    Require(dim > 0 && static_cast<std::uint64_t>(dim) <= (1ULL << 40) / size,
            "invalid tensor dimension/size");
    size *= static_cast<std::size_t>(dim);
  }
  return size;
}

ChunkPlan ReadChunkPlan(const std::filesystem::path& path,
                        const std::string& mode) {
  std::ifstream input(path);
  std::string word;
  ChunkPlan result;
  Require(static_cast<bool>(input >> result.abi) &&
              (result.abi == "qwen35-dflash-chunk-v3" || result.abi == "qwen35-dflash-mtp-v1" ||
               result.abi == "qwen35-dflash-chunk-v4" || result.abi == "qwen35-dflash-mtp-v2"),
          "invalid chunk plan ABI; regenerate AIR/OM and rebuild the C++ runner");
  Require(static_cast<bool>(input >> word >> result.capacity >>
                            result.vocabulary) &&
              word == "capacity",
          "missing chunk capacity");
  Require(result.capacity >= 64 && result.capacity <= 32704 &&
              result.capacity % 64 == 0 && result.vocabulary > 0,
          "invalid chunk capacity/vocabulary");
  Require(static_cast<bool>(input >> word >> result.draft_policy) &&
              word == "draft_prefill_policy" && (result.draft_policy == "single_draft16_64_gears" ||
                                               result.draft_policy == "static_draft16_64_oms"),
          "chunk plan needs single_draft16_64_gears; regenerate the plan with current AIR/OM and runner");
  const std::set<std::string> roles{"target_prefill", "target_decode",
                                    "target_verify", "draft", "draft_context64", "target_prefill_head", "target_prefill128",
                                    "target_prefill256", "target_prefill512"};
  Require(static_cast<bool>(input >> word), "truncated chunk plan");
  if (word == "prefill_residency") {
    std::string policy;
    Require(static_cast<bool>(input >> policy >> word) && (policy == "all" || policy == "used"),
            "invalid Prefill residency policy");
    result.all_prefills_resident = policy == "all";
  }
  while (word == "graph") {
    ChunkGraph graph;
    std::string filename;
    Require(static_cast<bool>(input >> graph.name >> std::quoted(filename) >>
                              graph.sha256),
            "truncated graph plan");
    Require(roles.count(graph.name) && !result.graphs.count(graph.name),
            "duplicate/unknown chunk graph");
    graph.model = filename;
    if (!(mode == "dflash" && graph.name == "target_decode") &&
        !(mode == "ordinary" &&
          (graph.name == "target_verify" || graph.name == "draft" || graph.name == "draft_context64"))) {
      Require(Sha256File(graph.model) == graph.sha256,
              "chunk OM SHA-256 mismatch: " + graph.name);
    }
    std::set<std::string> inputs, outputs;
    while (input >> word && (word == "I" || word == "O" || word == "C" || word == "W" || word == "static_gear64")) {
      if (word == "W") {
        std::string basename, payload, sha;
        std::size_t bytes = 0;
        Require(static_cast<bool>(input >> std::quoted(basename) >> std::quoted(payload) >> sha >> bytes),
                "truncated external Prefill weight");
        Require((graph.name == "target_prefill" || graph.name == "target_prefill128" ||
                 graph.name == "target_prefill256" || graph.name == "target_prefill512") &&
                    !basename.empty() && std::filesystem::path(basename).filename() == basename &&
                    basename != "." && basename != ".." && std::filesystem::path(payload).is_absolute() &&
                    bytes > 0 && bytes <= (1ULL << 40) && sha.size() == 64 &&
                    sha.find_first_not_of("0123456789abcdef") == std::string::npos &&
                    !graph.external_weights.count(basename), "invalid external Prefill weight: " + basename);
        graph.external_weights.emplace(basename, ChunkGraph::Constant{payload, sha, bytes});
        continue;
      }
      if (word == "static_gear64") {
        std::string alternate;
        Require(graph.name == "draft" && graph.static_model64.empty() &&
                    result.draft_policy == "static_draft16_64_oms" &&
                    static_cast<bool>(input >> std::quoted(alternate) >> graph.static_sha25664),
                "invalid static Draft M64 plan");
        graph.static_model64 = alternate;
        graph.static_rows = 16;
        Require(graph.static_model64 != graph.model, "static Draft gears need distinct OMs");
        if (mode != "ordinary")
          Require(Sha256File(graph.static_model64) == graph.static_sha25664,
                  "chunk static M64 OM SHA-256 mismatch");
        continue;
      }
      if (word == "C") {
        std::string name, filename, hash;
        std::size_t bytes = 0;
        Require(static_cast<bool>(input >> name >> std::quoted(filename) >> hash >> bytes),
                "truncated Draft constant input");
        const auto spec = std::find_if(graph.inputs.begin(), graph.inputs.end(),
                                      [&](const auto& value) { return value.name == name; });
        Require(graph.name == "draft" && name.rfind("draft_weight_", 0) == 0 &&
                    spec != graph.inputs.end() && spec->bytes() == bytes && !outputs.count(name) &&
                    !graph.constants.count(name), "invalid Draft constant input ABI");
        if (mode != "ordinary")
          Require(std::filesystem::file_size(filename) == bytes && Sha256File(filename) == hash,
                  "Draft constant size/hash mismatch: " + name);
        graph.constants.emplace(name, ChunkGraph::Constant{filename, hash, bytes});
        continue;
      }
      TensorSpec tensor;
      std::size_t rank = 0;
      Require(static_cast<bool>(input >> tensor.name >> tensor.dtype >> rank) &&
                  rank > 0 && rank <= 8,
              "invalid tensor descriptor");
      tensor.shape.resize(rank);
      for (auto& dim : tensor.shape)
        Require(static_cast<bool>(input >> dim), "truncated tensor shape");
      static_cast<void>(tensor.bytes());
      Require((word == "I" ? inputs : outputs).insert(tensor.name).second,
              "duplicate tensor name");
      (word == "I" ? graph.inputs : graph.outputs).push_back(std::move(tensor));
    }
    Require(word == "end" && !graph.inputs.empty() && !graph.outputs.empty(),
            "incomplete graph plan");
    if (graph.name == "draft" && result.draft_policy == "static_draft16_64_oms")
      Require(!graph.static_model64.empty() && graph.constants.empty(),
              "offline NZ Draft requires both static OMs and embedded weights");
    for (const auto& spec : graph.inputs)
      Require(spec.name.rfind("draft_weight_", 0) != 0 || graph.constants.count(spec.name),
              "compressed Draft input has no constant payload");
    const bool mtp = result.abi == "qwen35-dflash-mtp-v1" || result.abi == "qwen35-dflash-mtp-v2";
    ValidateVerifyDiscardOutputs(graph, mtp);
    if (mtp || result.abi == "qwen35-dflash-chunk-v4") {
      auto validate_recurrent = [](const auto& specs) {
        for (const auto& spec : specs) {
          if (spec.name.size() >= 10 &&
              spec.name.compare(spec.name.size() - 10, 10, "_recurrent") == 0)
            Require(spec.dtype == "float32", "committed recurrent state must be FP32");
        }
      };
      validate_recurrent(graph.inputs);
      validate_recurrent(graph.outputs);
    }
    result.graphs.emplace(graph.name, std::move(graph));
    Require(static_cast<bool>(input >> word), "missing chunk plan terminator");
  }
  Require(word == "done" && result.graphs.count("target_prefill") &&
              result.graphs.count("target_verify") &&
              result.graphs.count("draft"),
          "chunk plan needs prefill, verify and one draft; regenerate AIR/OM in a new bundle directory");
  Require(mode == "dflash" || result.graphs.count("target_decode"),
          "ordinary/paired execution requires target_decode");
  if (result.graphs.count("draft_context64"))
    ValidateContextPrefill(result.graphs.at("draft_context64"), result.graphs.at("draft"));
  if (result.graphs.count("target_prefill128")) {
    Require(result.graphs.count("draft_context64") && result.graphs.count("target_prefill_head"),
            "two-page Prefill requires the cache-only Draft and separate vocabulary Head");
    ValidateWidePrefill(result.graphs.at("target_prefill"), result.graphs.at("target_prefill128"), 2);
  }
  if (result.graphs.count("target_prefill256")) {
    Require(result.graphs.count("target_prefill128"), "four-page Prefill requires the M128 tail gear");
    ValidateWidePrefill(result.graphs.at("target_prefill"), result.graphs.at("target_prefill256"), 4);
  }
  if (result.graphs.count("target_prefill512")) {
    Require(result.graphs.count("target_prefill256"), "eight-page Prefill requires the M256 tail gear");
    ValidateWidePrefill(result.graphs.at("target_prefill"), result.graphs.at("target_prefill512"), 8);
  }
  const auto& first = result.graphs.at("target_prefill").outputs.front();
  const bool split = result.graphs.count("target_prefill_head") != 0;
  Require((first.name == "prefill_head_input") == split, "incomplete split Target Prefill plan");
  if (split) {
    const auto& head = result.graphs.at("target_prefill_head");
    Require(first.dtype == "float16" && first.shape.size() == 3 && first.shape[0] == 1 && first.shape[1] == 1 &&
                head.inputs.size() == 1 && head.inputs[0].name == first.name && head.inputs[0].dtype == first.dtype &&
                head.inputs[0].shape == first.shape && head.outputs.size() == 1 &&
                head.outputs[0].name == "target_top1" && head.outputs[0].dtype == "int64" &&
                head.outputs[0].shape == std::vector<std::int64_t>{1, 1},
            "invalid Target Prefill Head handoff or Top1 ABI");
  }
  Require(!(input >> word), "unexpected data after chunk plan");
  return result;
}

const GraphOutputs& ChunkExecutor::Execute(const std::vector<std::int64_t>&,
                                           std::int64_t) {
  throw std::logic_error("incremental executor requires the chunk scheduler");
}

GenerationMeasurement GenerateChunk(ChunkExecutor& executor,
                                    const std::vector<std::int64_t>& prompt,
                                    GenerationMode mode,
                                    const GenerationOptions& options) {
  Require(!prompt.empty() && options.max_new_tokens > 0 &&
              options.max_draft_tokens > 0,
          "invalid generation limits/prompt");
  Require(
      prompt.size() <= executor.sequence_length() &&
          options.max_new_tokens <= executor.sequence_length() - prompt.size(),
      "generation exceeds logical chunk capacity");
  auto valid_token = [&](std::int64_t token) {
    Require(token >= 0 && token < executor.vocabulary_size(),
            "token outside model vocabulary");
  };
  for (auto token : prompt) valid_token(token);
  for (auto token : options.eos_token_ids) valid_token(token);
  valid_token(options.pad_token_id);
  std::set<std::int64_t> eos(options.eos_token_ids.begin(),
                             options.eos_token_ids.end());
  GenerationMeasurement result;
  const auto reset_start = Clock::now();
  executor.Reset(
      options.pad_token_id);  // request reset stays outside measured prefill
  result.request_reset_ms = Ms(reset_start);
  try {
    const auto prefill_start = Clock::now();
    auto anchor = executor.Prefill(prompt, mode == GenerationMode::kDFlash);
    valid_token(anchor);
    result.generated_token_ids.push_back(anchor);
    result.prefill_ms = Ms(prefill_start);
    if (options.trace_rounds) {
      GenerationRound round;
      round.committed_prefix_length = prompt.size();
      round.stage = "target_prefill";
      round.target_token_ids = {anchor};
      round.emitted_token_ids = {anchor};
      round.fallback_token_id = anchor;
      result.rounds.push_back(std::move(round));
    }
    while (!eos.count(anchor) &&
           result.generated_token_ids.size() < options.max_new_tokens) {
      const auto start = Clock::now();
      const auto remaining =
          options.max_new_tokens - result.generated_token_ids.size();
      std::vector<std::int64_t> emitted;
      GenerationRound round;
      if (options.trace_rounds)
        round.committed_prefix_length = prompt.size() + result.generated_token_ids.size();
      if (mode == GenerationMode::kOrdinary) {
        emitted.push_back(executor.Decode(anchor));
        if (options.trace_rounds) {
          round.stage = "target_decode";
          round.target_token_ids = emitted;
          round.fallback_token_id = emitted.front();
        }
      } else {
        std::vector<std::int64_t> proposals;
        const auto proposal_count =
            std::min({remaining, options.max_draft_tokens, executor.draft_width()});
        const auto raw = executor.Propose(anchor, proposal_count);
        Require(raw.size() == executor.draft_width(), "draft width mismatch");
        for (std::size_t i = 0; i < proposal_count; ++i) {
          valid_token(raw[i]);
          proposals.push_back(raw[i]);
          if (eos.count(raw[i])) break;
        }
        std::vector<std::int64_t> block{anchor};
        block.insert(block.end(), proposals.begin(), proposals.end());
        const auto verified = executor.Verify(block);
        Require(verified.size() >= block.size(),
                "verify output is shorter than its valid rows");
        for (std::size_t i = 0; i < block.size(); ++i) valid_token(verified[i]);
        std::size_t accepted = 0;
        while (accepted < proposals.size() &&
               proposals[accepted] == verified[accepted])
          ++accepted;
        executor.Commit(
            accepted +
            1);  // publish/ack the fused OM result; no second OM call
        // A zero-accept round still commits its anchor. Keep drafting from the
        // Target correction on the next round, with the updated context.
        emitted.assign(proposals.begin(), proposals.begin() + accepted);
        if (emitted.empty() ||
            (!eos.count(emitted.back()) && emitted.size() < remaining))
          emitted.push_back(verified[accepted]);
        result.counters.drafted_tokens += proposals.size();
        result.counters.accepted_draft_tokens += accepted;
        result.counters.rejected_draft_tokens += proposals.size() - accepted;
        if (options.trace_rounds) {
          round.stage = "target_verify";
          round.proposed_token_ids = proposals;
          round.target_token_ids.assign(verified.begin(), verified.begin() + block.size());
          round.accepted_draft_token_ids.assign(proposals.begin(), proposals.begin() + accepted);
          if (emitted.size() > accepted) round.fallback_token_id = verified[accepted];
        }
      }
      Require(!emitted.empty() && emitted.size() <= remaining,
              "invalid committed token count");
      for (auto token : emitted) {
        valid_token(token);
        result.generated_token_ids.push_back(token);
      }
      anchor = emitted.back();
      const double elapsed = Ms(start);
      result.decode_iteration_ms.push_back(elapsed);
      result.decode_ms += elapsed;
      ++result.counters.decode_iterations;
      if (options.trace_rounds) {
        round.emitted_token_ids = emitted;
        result.rounds.push_back(std::move(round));
      }
    }
    result.stop_reason = eos.count(anchor) ? "eos" : "max_new_tokens";
    result.model_total_ms = result.prefill_ms + result.decode_ms;
    result.counters.graph_calls = executor.graph_calls();
    result.stage_ms = executor.stage_ms();
  } catch (...) {
    executor.Abort();
    throw;
  }
  return result;
}
}  // namespace qwen35::dflash
