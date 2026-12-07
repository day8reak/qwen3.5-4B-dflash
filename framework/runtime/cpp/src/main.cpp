#include "qwen35_dflash/acl_executor.hpp"
#include "qwen35_dflash/chunk.hpp"
#include "qwen35_dflash/generation.hpp"
#include "qwen35_dflash/sha256.hpp"
#include "qwen35_dflash/stage_profile.hpp"
#include "qwen35_dflash/matmul_probe.hpp"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef QWEN35_DFLASH_RUNNER_VERSION
#define QWEN35_DFLASH_RUNNER_VERSION "dev"
#endif

namespace {

using qwen35::dflash::BenchmarkResult;
using qwen35::dflash::Distribution;
using qwen35::dflash::GenerationMeasurement;
using qwen35::dflash::PairedBenchmarkResult;

struct PromptCase {
  std::string id;
  std::vector<std::int64_t> tokens;
};

struct Arguments {
  std::filesystem::path model;
  std::string model_sha256;
  std::filesystem::path output;
  std::vector<std::int64_t> prompt_token_ids;
  std::vector<PromptCase> prompt_batch;
  std::string prompt_batch_sha256;
  std::vector<std::int64_t> eos_token_ids;
  std::int64_t pad_token_id = 0;
  std::size_t max_new_tokens = 32;
  std::size_t max_draft_tokens = 15;
  std::size_t warmup = 3;
  std::size_t repetitions = 10;
  std::size_t check_prefill_prefix = 0;
  std::filesystem::path capture_draft_head;
  bool trace_rounds = false;
  bool low_memory = false;
  std::size_t debug_draft_replay = 0;
  std::string debug_draft_workspace = "shared";
  std::filesystem::path debug_draft_inputs;
  int device_id = 0;
  std::string model_kind = "recompute";
  std::string mode = "paired";
  qwen35::dflash::ProfileOptions profile;
};

void Usage(std::ostream& stream) {
  stream
      << "Usage: qwen35_dflash_acl_runner [options]\n"
      << "  --matmul-probe               static FP16 I/O OM diagnostic; use validate_draft_matmul_om.py --runner\n"
      << "  --model PATH                 hash-locked integrated OM\n"
      << "  --model-sha256 HEX           expected OM SHA-256\n"
      << "  --model-kind TYPE            recompute or chunk (model is a loading plan)\n"
      << "  --mode MODE                  paired, ordinary or dflash; default paired\n"
      << "  --low-memory                 chunk paired: measure ordinary, unload, then DFlash\n"
      << "  --output PATH                paired JSON report\n"
      << "  --prompt-token-ids CSV       non-empty pretokenized prompt\n"
      << "  --prompt-batch PATH          chunk paired: run all prompts in one loaded process (unlimited prompt count)\n"
      << "                               also supports dflash-only batch for ordinary baseline reuse\n"
      << "  --prompt-batch-sha256 HEX    expected batch file hash; replaces --prompt-token-ids\n"
      << "  --eos-token-ids CSV          optional EOS token IDs\n"
      << "  --pad-token-id ID            default 0\n"
      << "  --max-new-tokens N           default 32\n"
      << "  --max-draft-tokens N         default 15\n"
      << "  --warmup N                   non-negative; default 3\n"
      << "  --repetitions N              positive; default 10\n"
      << "  --device-id N                default 0\n";
  stream << "  --debug-draft-replay N       frozen-input Draft diagnostic; N calls per phase, no msprof\n"
         << "  --debug-draft-workspace MODE shared (default) or private; debug replay only\n"
         << "  --debug-draft-inputs PATH    reuse a previous replay's inputs directory\n";
  stream << "  --trace-rounds               record chunk proposals, verify and emitted tokens\n";
  stream << "  --check-prefill-prefix N     after a DFlash batch, compare gears and hash prefix states outside timing\n";
  stream << "  --capture-draft-head PATH    save post-norm rows and proposal IDs from diagnostic Draft OMs\n";
  stream << "  --profile-stage STAGE       diagnostic prefill/decode (ordinary), prefill/draft/verify (dflash), or all\n"
         << "  --profile-mode MODE         ordinary or dflash; use tools/run_msprof.sh --profile-backend cpp\n"
         << "  --profile-output PATH       new raw msprof directory (controller owned)\n"
         << "  --profile-warmup N          unprofiled fresh-state warmups; default 1\n"
         << "  --profile-audit-draft-inputs true|false  hash Draft inputs outside capture; default false\n"
         << "  --profile-aic-metrics NAME  default PipeUtilization\n";
}

std::string Trim(std::string value) {
  const auto first = std::find_if_not(value.begin(), value.end(), [](char item) {
    return std::isspace(static_cast<unsigned char>(item)) != 0;
  });
  const auto last = std::find_if_not(value.rbegin(), value.rend(), [](char item) {
                      return std::isspace(static_cast<unsigned char>(item)) != 0;
                    }).base();
  if (first >= last) {
    return {};
  }
  return std::string(first, last);
}

std::int64_t ParseInt64(const std::string& text, const char* name) {
  std::size_t consumed = 0;
  long long value = 0;
  try {
    value = std::stoll(text, &consumed, 10);
  } catch (const std::exception&) {
    throw std::invalid_argument(std::string(name) + " is not an integer");
  }
  if (consumed != text.size()) {
    throw std::invalid_argument(std::string(name) + " is not an integer");
  }
  return static_cast<std::int64_t>(value);
}

std::size_t ParseSize(const std::string& text, const char* name) {
  const std::int64_t value = ParseInt64(text, name);
  if (value <= 0) {
    throw std::invalid_argument(std::string(name) + " must be positive");
  }
  return static_cast<std::size_t>(value);
}

std::vector<std::int64_t> ParseTokenIds(
    const std::string& text,
    bool allow_empty,
    const char* name) {
  std::vector<std::int64_t> result;
  if (Trim(text).empty()) {
    if (allow_empty) {
      return result;
    }
    throw std::invalid_argument(std::string(name) + " must not be empty");
  }
  std::size_t start = 0;
  while (start <= text.size()) {
    const std::size_t separator = text.find(',', start);
    const std::string item = Trim(text.substr(
        start,
        separator == std::string::npos ? std::string::npos : separator - start));
    if (item.empty()) {
      throw std::invalid_argument(std::string(name) + " contains an empty item");
    }
    const std::int64_t value = ParseInt64(item, name);
    if (value < 0) {
      throw std::invalid_argument(std::string(name) + " contains a negative ID");
    }
    result.push_back(value);
    if (separator == std::string::npos) {
      break;
    }
    start = separator + 1;
  }
  return result;
}

std::map<std::string, std::string> ParseOptions(int argc, char** argv) {
  std::map<std::string, std::string> result;
  for (int index = 1; index < argc; ++index) {
    std::string argument(argv[index]);
    if (argument == "--help" || argument == "-h") {
      Usage(std::cout);
      std::exit(0);
    }
    if (argument.rfind("--", 0) != 0) {
      throw std::invalid_argument("unexpected positional argument: " + argument);
    }
    const std::size_t equals = argument.find('=');
    std::string name;
    std::string value;
    if (argument == "--trace-rounds" || argument == "--low-memory") {
      name = argument.substr(2);
      value = "true";
    } else if (equals != std::string::npos) {
      name = argument.substr(2, equals - 2);
      value = argument.substr(equals + 1);
    } else {
      name = argument.substr(2);
      if (index + 1 >= argc) {
        throw std::invalid_argument("missing value for --" + name);
      }
      value = argv[++index];
    }
    if (!result.emplace(name, value).second) {
      throw std::invalid_argument("option repeated: --" + name);
    }
  }
  return result;
}

std::string TakeRequired(
    std::map<std::string, std::string>* values,
    const std::string& name) {
  const auto iterator = values->find(name);
  if (iterator == values->end()) {
    throw std::invalid_argument("missing required option --" + name);
  }
  std::string result = iterator->second;
  values->erase(iterator);
  return result;
}

std::string TakeOptional(
    std::map<std::string, std::string>* values,
    const std::string& name,
    std::string fallback) {
  const auto iterator = values->find(name);
  if (iterator == values->end()) {
    return fallback;
  }
  std::string result = iterator->second;
  values->erase(iterator);
  return result;
}

Arguments ParseArguments(int argc, char** argv) {
  auto values = ParseOptions(argc, argv);
  Arguments result;
  result.model = TakeRequired(&values, "model");
  result.model_sha256 = TakeRequired(&values, "model-sha256");
  result.model_kind = TakeOptional(&values, "model-kind", "recompute");
  result.mode = TakeOptional(&values, "mode", "paired");
  if (result.mode != "paired" && result.mode != "ordinary" && result.mode != "dflash") {
    throw std::invalid_argument("mode must be paired, ordinary or dflash");
  }
  if (result.model_kind != "recompute" && result.model_kind != "chunk") {
    throw std::invalid_argument("model-kind must be recompute or chunk");
  }
  const auto trace_rounds = TakeOptional(&values, "trace-rounds", "false");
  if (trace_rounds != "true" && trace_rounds != "false")
    throw std::invalid_argument("trace-rounds must be true or false");
  result.trace_rounds = trace_rounds == "true";
  const auto low_memory = TakeOptional(&values, "low-memory", "false");
  if (low_memory != "true" && low_memory != "false")
    throw std::invalid_argument("low-memory must be true or false");
  result.low_memory = low_memory == "true";
  if (result.trace_rounds && result.model_kind != "chunk")
    throw std::invalid_argument("trace-rounds requires --model-kind chunk");
  result.output = TakeRequired(&values, "output");
  const auto batch_path = TakeOptional(&values, "prompt-batch", "");
  result.prompt_batch_sha256 = TakeOptional(&values, "prompt-batch-sha256", "");
  if (batch_path.empty()) {
    if (!result.prompt_batch_sha256.empty()) throw std::invalid_argument("batch hash requires --prompt-batch");
    result.prompt_token_ids = ParseTokenIds(
        TakeRequired(&values, "prompt-token-ids"), false, "prompt-token-ids");
  } else {
    if (values.count("prompt-token-ids")) throw std::invalid_argument("prompt-batch and prompt-token-ids are exclusive");
    if (qwen35::dflash::Sha256File(batch_path) != result.prompt_batch_sha256)
      throw std::invalid_argument("prompt batch SHA-256 differs");
    std::ifstream input(batch_path);
    std::string header, line;
    std::getline(input, header);
    if (header != "QWEN35_PROMPT_BATCH_V1") throw std::invalid_argument("unsupported prompt batch format");
    std::map<std::string, bool> ids;
    while (std::getline(input, line)) {
      std::istringstream row(line);
      std::string id, csv, extra;
      if (!(row >> id >> std::quoted(csv)) || (row >> extra) || id.empty() || id.size() > 64 ||
          id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") != std::string::npos ||
          !ids.emplace(id, true).second)
        throw std::invalid_argument("invalid/duplicate prompt batch row");
      result.prompt_batch.push_back({id, ParseTokenIds(csv, false, "batch tokens")});
    }
    if (result.prompt_batch.empty()) throw std::invalid_argument("prompt batch is empty");
  }
  const auto prefix = ParseInt64(TakeOptional(&values, "check-prefill-prefix", "0"), "check-prefill-prefix");
  if (prefix < 0 || (prefix > 0 && (result.mode != "dflash" || result.model_kind != "chunk" ||
      std::none_of(result.prompt_batch.begin(), result.prompt_batch.end(), [&](const auto& item) {
        return item.tokens.size() >= static_cast<std::size_t>(prefix);
      })))) throw std::invalid_argument("prefix check needs a DFlash chunk batch with a sufficiently long prompt");
  result.check_prefill_prefix = static_cast<std::size_t>(prefix);
  result.eos_token_ids = ParseTokenIds(
      TakeOptional(&values, "eos-token-ids", ""), true, "eos-token-ids");
  result.pad_token_id = ParseInt64(
      TakeOptional(&values, "pad-token-id", "0"), "pad-token-id");
  result.max_new_tokens = ParseSize(
      TakeOptional(&values, "max-new-tokens", "32"), "max-new-tokens");
  result.max_draft_tokens = ParseSize(
      TakeOptional(&values, "max-draft-tokens", "15"), "max-draft-tokens");
  const auto warmup = ParseInt64(TakeOptional(&values, "warmup", "3"), "warmup");
  if (warmup < 0) throw std::invalid_argument("warmup must be non-negative");
  result.warmup = static_cast<std::size_t>(warmup);
  result.repetitions = ParseSize(
      TakeOptional(&values, "repetitions", "10"), "repetitions");
  result.capture_draft_head = TakeOptional(&values, "capture-draft-head", "");
  if (!result.capture_draft_head.empty() &&
      (result.model_kind != "chunk" || result.mode != "dflash" || result.prompt_batch.empty() ||
       result.warmup != 0 || result.repetitions != 1 || !result.trace_rounds))
    throw std::invalid_argument("Draft Head capture requires a traced DFlash chunk batch with 0 warmup and 1 repetition");
  const std::int64_t device_id = ParseInt64(
      TakeOptional(&values, "device-id", "0"), "device-id");
  if (device_id < 0) {
    throw std::invalid_argument("device-id must be non-negative");
  }
  result.device_id = static_cast<int>(device_id);
  result.profile.stage = TakeOptional(&values, "profile-stage", "");
  result.profile.mode = TakeOptional(&values, "profile-mode", "dflash");
  result.profile.output = TakeOptional(&values, "profile-output", "");
  result.profile.metrics = TakeOptional(&values, "profile-aic-metrics", "PipeUtilization");
  const auto profile_warmup = ParseInt64(TakeOptional(&values, "profile-warmup", "1"), "profile-warmup");
  if (profile_warmup < 0) throw std::invalid_argument("profile-warmup must be non-negative");
  result.profile.warmup = static_cast<std::size_t>(profile_warmup);
  result.profile.device_id = result.device_id;
  const auto audit_draft_inputs = TakeOptional(&values, "profile-audit-draft-inputs", "false");
  if (audit_draft_inputs != "true" && audit_draft_inputs != "false")
    throw std::invalid_argument("profile-audit-draft-inputs must be true or false");
  result.profile.audit_draft_inputs = audit_draft_inputs == "true";
  if (!result.profile.stage.empty()) {
    if (result.model_kind != "chunk") throw std::invalid_argument("stage capture requires --model-kind chunk");
    if (result.mode != "paired" && result.mode != result.profile.mode) throw std::invalid_argument("mode disagrees with profile-mode");
    result.mode = result.profile.mode;
    qwen35::dflash::ValidateProfileOptions(result.profile);
    if (std::filesystem::exists(result.output) || std::filesystem::is_symlink(result.output)) {
      throw std::invalid_argument("profile report must be a new file");
    }
  } else if (!result.profile.output.empty() || result.profile.mode != "dflash" || result.profile.audit_draft_inputs) {
    throw std::invalid_argument("profile-output/profile-mode/profile-audit-draft-inputs requires profile-stage");
  }
  const auto debug_replay = TakeOptional(&values, "debug-draft-replay", "");
  const auto debug_workspace = TakeOptional(&values, "debug-draft-workspace", "");
  result.debug_draft_inputs = TakeOptional(&values, "debug-draft-inputs", "");
  if (!debug_replay.empty()) {
    result.debug_draft_replay = ParseSize(debug_replay, "debug-draft-replay");
    result.debug_draft_workspace = debug_workspace.empty() ? "shared" : debug_workspace;
    if (result.debug_draft_replay > 1000 || result.model_kind != "chunk" ||
        result.mode != "dflash" || !result.profile.stage.empty() || result.low_memory)
      throw std::invalid_argument("debug-draft-replay needs chunk dflash mode, 1..1000 calls and no profiler");
    if (result.debug_draft_workspace != "shared" && result.debug_draft_workspace != "private")
      throw std::invalid_argument("debug-draft-workspace must be shared or private");
    const char* profiling = std::getenv("PROFILING_MODE");
    if (profiling && *profiling && std::string(profiling) != "false")
      throw std::invalid_argument("debug replay requires an environment without PROFILING_MODE");
    if (std::filesystem::exists(result.output) || std::filesystem::is_symlink(result.output))
      throw std::invalid_argument("debug replay report must be new");
  } else if (!debug_workspace.empty() || !result.debug_draft_inputs.empty()) {
    throw std::invalid_argument("debug-draft-workspace/inputs requires debug-draft-replay");
  }
  if (!values.empty()) {
    throw std::invalid_argument("unknown option --" + values.begin()->first);
  }
  if (result.low_memory && (result.model_kind != "chunk" ||
      (result.mode != "paired" && (result.mode != "dflash" || result.prompt_batch.empty())) ||
      !result.profile.stage.empty()))
    throw std::invalid_argument("low-memory requires chunk paired mode or a dflash-only batch without profiling");
  if (!result.prompt_batch.empty() && (result.model_kind != "chunk" || result.mode == "ordinary" ||
      result.debug_draft_replay || !result.profile.stage.empty()))
    throw std::invalid_argument("prompt batch requires chunk paired/dflash mode without debug replay/profiling");
  if (result.pad_token_id < 0) {
    throw std::invalid_argument("pad-token-id must be non-negative");
  }
  if (result.repetitions == 0)
    throw std::invalid_argument("repetitions must be positive");
  std::transform(
      result.model_sha256.begin(),
      result.model_sha256.end(),
      result.model_sha256.begin(),
      [](unsigned char item) { return static_cast<char>(std::tolower(item)); });
  if (result.model_sha256.size() != 64 ||
      !std::all_of(
          result.model_sha256.begin(),
          result.model_sha256.end(),
          [](unsigned char item) { return std::isxdigit(item) != 0; })) {
    throw std::invalid_argument("model-sha256 must be 64 hexadecimal characters");
  }
  return result;
}

std::string JsonEscape(const std::string& value) {
  std::ostringstream output;
  for (const unsigned char item : value) {
    switch (item) {
      case '"':
        output << "\\\"";
        break;
      case '\\':
        output << "\\\\";
        break;
      case '\b':
        output << "\\b";
        break;
      case '\f':
        output << "\\f";
        break;
      case '\n':
        output << "\\n";
        break;
      case '\r':
        output << "\\r";
        break;
      case '\t':
        output << "\\t";
        break;
      default:
        if (item < 0x20U) {
          output << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                 << static_cast<int>(item) << std::dec;
        } else {
          output << static_cast<char>(item);
        }
    }
  }
  return output.str();
}

void WriteTokenIds(
    std::ostream& output,
    const std::vector<std::int64_t>& values) {
  output << '[';
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index != 0) {
      output << ',';
    }
    output << values[index];
  }
  output << ']';
}

void WriteDoubles(std::ostream& output, const std::vector<double>& values) {
  output << '[';
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index != 0) {
      output << ',';
    }
    output << values[index];
  }
  output << ']';
}

void WriteDistribution(std::ostream& output, const Distribution& value) {
  output << "{\"count\":" << value.count << ",\"min\":" << value.min
         << ",\"max\":" << value.max << ",\"mean\":" << value.mean
         << ",\"median\":" << value.median << ",\"p90\":" << value.p90
         << ",\"population_stdev\":" << value.population_stdev << '}';
}

void WriteRound(std::ostream& output, const qwen35::dflash::GenerationRound& round) {
  output << "{\"committed_prefix_length\":" << round.committed_prefix_length
         << ",\"stage\":\"" << JsonEscape(round.stage) << "\""
         << ",\"proposed_token_ids\":";
  WriteTokenIds(output, round.proposed_token_ids);
  output << ",\"target_token_ids\":";
  WriteTokenIds(output, round.target_token_ids);
  output << ",\"accepted_draft_token_ids\":";
  WriteTokenIds(output, round.accepted_draft_token_ids);
  output << ",\"emitted_token_ids\":";
  WriteTokenIds(output, round.emitted_token_ids);
  output << ",\"fallback_token_id\":";
  if (round.fallback_token_id < 0) output << "null";
  else output << round.fallback_token_id;
  output << '}';
}

// Locate the first cross-mode divergence in representative measurement 0.
// Repeatability is reported separately; never align round numbers
// across ordinary (one token) and DFlash (several tokens) execution.
void WriteRoundLocation(std::ostream& output, const BenchmarkResult& result, std::size_t token_index) {
  if (!result.measurements.empty()) {
    const auto& rounds = result.measurements.front().rounds;
    std::size_t offset = 0;
    for (std::size_t i = 0; i < rounds.size(); ++i) {
      if (token_index >= offset && token_index - offset < rounds[i].emitted_token_ids.size()) {
        output << "{\"measurement_repetition\":0,\"round_index\":" << i
               << ",\"emitted_index\":" << token_index - offset << ",\"round\":";
        WriteRound(output, rounds[i]);
        output << ",\"previous_round\":";
        if (i) WriteRound(output, rounds[i - 1]);
        else output << "null";
        output << '}';
        return;
      }
      offset += rounds[i].emitted_token_ids.size();
    }
  }
  output << "null";
}

void WriteParityDifference(std::ostream& output, const PairedBenchmarkResult& result, std::size_t prompt_length) {
  const auto& expected = result.ordinary.stable_generated_token_ids;
  const auto& actual = result.dflash.stable_generated_token_ids;
  for (std::size_t i = 0; i < std::max(expected.size(), actual.size()); ++i) {
    if (i < expected.size() && i < actual.size() && expected[i] == actual[i]) continue;
    output << "{\"field\":\"generated_token_ids\",\"index\":" << i
           << ",\"absolute_token_position\":" << prompt_length + i
           << ",\"ordinary_token_id\":";
    if (i < expected.size()) output << expected[i]; else output << "null";
    output << ",\"dflash_token_id\":";
    if (i < actual.size()) output << actual[i]; else output << "null";
    output << ",\"ordinary_location\":";
    WriteRoundLocation(output, result.ordinary, i);
    output << ",\"dflash_location\":";
    WriteRoundLocation(output, result.dflash, i);
    output << '}';
    return;
  }
  if (result.eos_mismatches) {
    output << "{\"field\":\"stop_reason\",\"ordinary\":\""
           << JsonEscape(result.ordinary.stable_stop_reason) << "\",\"dflash\":\""
           << JsonEscape(result.dflash.stable_stop_reason) << "\"}";
  } else {
    output << "null";
  }
}

void WriteMeasurement(
    std::ostream& output,
    const GenerationMeasurement& value,
    std::size_t repetition) {
  output << "{\"repetition\":" << repetition
         << ",\"generated_token_ids\":";
  WriteTokenIds(output, value.generated_token_ids);
  output << ",\"stop_reason\":\"" << JsonEscape(value.stop_reason) << "\""
         << ",\"counters\":{\"graph_calls\":"
         << value.counters.graph_calls << ",\"drafted_tokens\":"
         << value.counters.drafted_tokens
         << ",\"accepted_draft_tokens\":"
         << value.counters.accepted_draft_tokens
         << ",\"rejected_draft_tokens\":"
         << value.counters.rejected_draft_tokens
         << ",\"decode_iterations\":"
         << value.counters.decode_iterations
         << ",\"speculation_disable_events\":"
         << value.counters.speculation_disable_events
         << ",\"target_only_fallback_rounds\":"
         << value.counters.target_only_fallback_rounds << "},\"latency_ms\":{"
         << "\"prefill\":" << value.prefill_ms
         << ",\"request_reset\":" << value.request_reset_ms
         << ",\"decode\":" << value.decode_ms
         << ",\"model_total\":" << value.model_total_ms
         << "},\"decode_iteration_ms\":";
  WriteDoubles(output, value.decode_iteration_ms);
  output << ",\"stage_ms\":{";
  bool first_stage = true;
  for (const auto& stage : value.stage_ms) {
    if (!first_stage) output << ',';
    first_stage = false;
    output << '\"' << JsonEscape(stage.first) << "\":";
    WriteDoubles(output, stage.second);
  }
  output << '}';
  if (!value.rounds.empty()) {
    output << ",\"rounds\":[";
    bool first_round = true;
    for (const auto& round : value.rounds) {
      if (!first_round) output << ',';
      first_round = false;
      WriteRound(output, round);
    }
    output << ']';
  }
  output << '}';
}

const char* BenchmarkStatus(const BenchmarkResult& value) {
  return value.repeatable ? "PASS" : "PASS_WITH_OBSERVATIONS";
}

void WriteRepeatability(std::ostream& output, const BenchmarkResult& value) {
  output << "{\"status\":\"" << (value.repeatable ? "STABLE" : "DRIFT_OBSERVED")
         << "\",\"reference_repetition\":0,\"compared_repetitions\":"
         << value.measurements.size() - 1 << ",\"differences\":[";
  bool first = true;
  const auto& expected = value.stable_generated_token_ids;
  for (std::size_t r = 1; r < value.measurements.size(); ++r) {
    const auto& m = value.measurements[r];
    const auto& actual = m.generated_token_ids;
    std::size_t count = 0, index = 0;
    for (std::size_t i = 0; i < std::max(expected.size(), actual.size()); ++i) {
      if (i < expected.size() && i < actual.size() && expected[i] == actual[i]) continue;
      if (count == 0) index = i;
      ++count;
    }
    const bool stop_changed = m.stop_reason != value.stable_stop_reason;
    if (!count && !stop_changed) continue;
    if (!first) output << ',';
    first = false;
    output << "{\"repetition\":" << r << ",\"token_id_mismatches\":" << count
           << ",\"reference_token_count\":" << expected.size()
           << ",\"token_count\":" << actual.size()
           << ",\"stop_reason_changed\":" << (stop_changed ? "true" : "false")
           << ",\"reference_stop_reason\":\"" << JsonEscape(value.stable_stop_reason)
           << "\",\"stop_reason\":\"" << JsonEscape(m.stop_reason)
           << "\",\"first_difference\":";
    if (count) {
      output << "{\"index\":" << index << ",\"reference_token_id\":";
      if (index < expected.size()) output << expected[index]; else output << "null";
      output << ",\"token_id\":";
      if (index < actual.size()) output << actual[index]; else output << "null";
      output << '}';
    } else output << "null";
    output << '}';
  }
  output << "]}";
}

void WriteBenchmark(std::ostream& output, const BenchmarkResult& value) {
  output << "{\"status\":\"" << BenchmarkStatus(value) << "\",\"generation_mode\":\""
         << qwen35::dflash::ModeName(value.mode) << "\",\"warmup\":"
         << value.warmup << ",\"repetitions\":" << value.repetitions
         << ",\"representative_repetition\":0,\"representative_generated_token_ids\":";
  WriteTokenIds(output, value.stable_generated_token_ids);
  output << ",\"representative_stop_reason\":\"" << JsonEscape(value.stable_stop_reason)
         << "\",\"stable_generated_token_ids\":";
  if (value.repeatable) WriteTokenIds(output, value.stable_generated_token_ids);
  else output << "null";
  output << ",\"stable_stop_reason\":";
  if (value.repeatable) output << '\"' << JsonEscape(value.stable_stop_reason) << '\"';
  else output << "null";
  output << ",\"repeatability\":";
  WriteRepeatability(output, value);
  output << ",\"latency_ms\":{";
  output << "\"prefill\":";
  WriteDistribution(output, value.prefill_ms);
  output << ",\"decode\":";
  WriteDistribution(output, value.decode_ms);
  output << ",\"model_total\":";
  WriteDistribution(output, value.model_total_ms);
  output << "},\"totals\":{\"generated_tokens\":" << value.total_generated_tokens
         << ",\"graph_calls\":" << value.total_graph_calls
         << ",\"drafted_tokens\":" << value.total_drafted_tokens
         << ",\"accepted_draft_tokens\":"
         << value.total_accepted_draft_tokens
         << ",\"rejected_draft_tokens\":"
         << value.total_rejected_draft_tokens
         << "},\"acceptance_rate\":" << value.acceptance_rate
         << ",\"generated_tokens_per_second\":"
         << value.generated_tokens_per_second << ",\"measurements\":[";
  for (std::size_t index = 0; index < value.measurements.size(); ++index) {
    if (index != 0) {
      output << ',';
    }
    WriteMeasurement(output, value.measurements[index], index);
  }
  output << "]}";
}

void WriteReport(
    std::ostream& output,
    const Arguments& arguments,
    const qwen35::dflash::GraphExecutor& executor,
    double load_ms,
    double benchmark_wall_ms,
    const PairedBenchmarkResult& result,
    double unload_ms = 0.0,
    const std::string& error = {}) {
  const bool pass = result.token_id_mismatches == 0 && result.eos_mismatches == 0;
  const bool stable = result.ordinary.repeatable && result.dflash.repeatable;
  const auto* chunk = dynamic_cast<const qwen35::dflash::ChunkExecutor*>(&executor);
  const bool context_prefill = chunk && chunk->has_context_only_prefill();
  const bool split_head = chunk && chunk->has_separate_prefill_head();
  const bool prefill128 = chunk && chunk->has_target_prefill128();
  const bool prefill256 = chunk && chunk->has_target_prefill256();
  const bool prefill512 = chunk && chunk->has_target_prefill512();
  std::size_t max_resident = 1;
  if (chunk) {
    max_resident = (arguments.low_memory || arguments.mode == "dflash" ? 3 : 4)
        + context_prefill + split_head + prefill128 + prefill256 + prefill512
        + (chunk->draft_prefill_policy() == "static_draft16_64_oms");
    if (prefill128 && arguments.mode == "dflash") max_resident = chunk->resident_om_count();
  }
  double ordinary_decode_ms = 0.0, dflash_decode_ms = 0.0;
  for (const auto& measurement : result.ordinary.measurements)
    ordinary_decode_ms += measurement.decode_ms;
  for (const auto& measurement : result.dflash.measurements)
    dflash_decode_ms += measurement.decode_ms;
  output << std::setprecision(17)
         << "{\"schema_version\":1,\"status\":\"" << (pass ? (stable ? "PASS" : "PASS_WITH_OBSERVATIONS") : "FAIL") << "\","
         << "\"scope\":\"AscendCL C++ " << (arguments.mode == "dflash" ? "DFlash-only" : "paired")
         << " OM model loop\","
         << "\"runner_id\":\"qwen35-dflash-ascendcl-cpp-v1\","
         << "\"runner_version\":\""
         << JsonEscape(QWEN35_DFLASH_RUNNER_VERSION) << "\","
         << "\"cpu_fallback\":false,\"device_id\":"
         << arguments.device_id << ",\"model\":{\"path\":\""
         << JsonEscape(std::filesystem::absolute(arguments.model).string())
         << "\",\"sha256\":\"" << arguments.model_sha256 << "\"},";
  if (arguments.model_kind == "chunk") {
    output << "\"abi\":{\"id\":\""
           << JsonEscape(dynamic_cast<const qwen35::dflash::ChunkExecutor&>(executor).abi_id())
           << "\",\"graph_count\":" << (4 + context_prefill + split_head + prefill128 + prefill256 + prefill512) << ",\"draft_context_rows\":16"
           << ",\"draft_context_gears\":[16,64],\"draft_prefill_policy\":\""
           << JsonEscape(dynamic_cast<const qwen35::dflash::ChunkExecutor&>(executor).draft_prefill_policy())
           << "\",\"om_count\":" << chunk->om_count()
           << (context_prefill ? ",\"context_only_prefill\":true" : "")
           << (split_head ? ",\"split_target_prefill_head\":true" : "")
           << (prefill128 ? ",\"target_prefill128\":true" : "")
           << (prefill256 ? ",\"target_prefill256\":true" : "")
           << (prefill512 ? ",\"target_prefill512\":true" : "")
           << ",\"sequence_length\":";
  } else {
    output << "\"abi\":{\"input_names\":[\"input_ids\",\"attention_mask\"],"
         << "\"output_names\":[\"target_top1\",\"draft_top1\"],"
         << "\"dtype\":\"int64\",\"sequence_length\":";
  }
  output << executor.sequence_length() << ",\"draft_width\":"
         << executor.draft_width() << "},\"protocol\":{\"warmup\":"
         << arguments.warmup << ",\"repetitions\":"
         << arguments.repetitions
         << ",\"order\":\"" << (arguments.mode == "dflash" ? "DFlash only; ordinary baseline external" : arguments.low_memory
              ? "ordinary then DFlash with model unload between modes"
              : "alternating ordinary/DFlash in one loaded process") << "\","
         << "\"low_memory\":" << (arguments.low_memory ? "true" : "false") << ','
         << "\"dflash_speculation_policy\":\"always_on\","
         << "\"om_io_binding\":\"" << (arguments.model_kind == "chunk" ? "prebound_ping_pong" : "static") << "\","
         << "\"repeatability_policy\":\"observe\","
         << "\"max_resident_models\":" << max_resident << ','
         << "\"synchronization\":\"one aclrtSynchronizeStream after queued H2D, execute, D2H\","
         << "\"model_load_excluded_from_latency\":true,"
         << "\"round_trace_enabled\":" << (arguments.trace_rounds ? "true" : "false") << ","
         << "\"request_reset_excluded_from_latency\":" << (arguments.model_kind == "chunk" ? "true" : "false") << "},"
         << "\"prompt_token_ids\":";
  WriteTokenIds(output, arguments.prompt_token_ids);
  output << ",\"eos_token_ids\":";
  WriteTokenIds(output, arguments.eos_token_ids);
  output << ",\"limits\":{\"max_new_tokens\":"
         << arguments.max_new_tokens << ",\"max_draft_tokens\":"
         << arguments.max_draft_tokens << "},\"startup_ms\":{\"acl_and_model_load\":"
         << load_ms << ",\"paired_benchmark_wall\":" << benchmark_wall_ms
         << ",\"mode_switch_unload\":" << unload_ms
         << '}';
  if (arguments.mode != "dflash") {
    output << ",\"ordinary\":";
    WriteBenchmark(output, result.ordinary);
  }
  output << ",\"dflash\":";
  WriteBenchmark(output, result.dflash);
  if (arguments.mode == "dflash") {
    output << ",\"ordinary_parity\":{\"status\":\"NOT_RUN\"},\"formal_latency_evidence\":false}";
    return;
  }
  if (!stable && pass) output << ",\"formal_latency_evidence\":false";
  if (!pass) {
    output << ",\"failure_stage\":\"ordinary_dflash_parity\",\"formal_latency_evidence\":false,\"error\":\""
           << JsonEscape(error.empty() ? "DFlash output differs from the ordinary greedy authority" : error) << '"';
  }
  output << ",\"ordinary_parity\":{\"scope\":\"representative measurement 0 from each mode\","
         << "\"status\":\"" << (pass ? "PASS" : "FAIL") << "\","
         << "\"token_id_mismatches\":" << result.token_id_mismatches
         << ",\"eos_mismatches\":" << result.eos_mismatches
         << ",\"first_difference\":";
  WriteParityDifference(output, result, arguments.prompt_token_ids.size());
  output << "},\"speedup_scope\":\"decode_loop\",\"dflash_decode_time_speedup\":";
  if (pass && ordinary_decode_ms > 0.0 && dflash_decode_ms > 0.0)
    output << ordinary_decode_ms / dflash_decode_ms;
  else output << "null";
  output << '}';
}

void AtomicWrite(
    const std::filesystem::path& path,
    const std::string& payload) {
  const std::filesystem::path absolute = std::filesystem::absolute(path);
  if (std::filesystem::exists(absolute)) {
    throw std::runtime_error("refusing to overwrite output: " + absolute.string());
  }
  std::filesystem::create_directories(absolute.parent_path());
  const std::filesystem::path temporary = absolute.string() + ".tmp";
  if (std::filesystem::exists(temporary)) {
    throw std::runtime_error(
        "temporary output already exists: " + temporary.string());
  }
  {
    std::ofstream stream(temporary, std::ios::binary);
    if (!stream) {
      throw std::runtime_error("cannot create output: " + temporary.string());
    }
    stream << payload << '\n';
    stream.flush();
    if (!stream) {
      throw std::runtime_error("failed while writing output: " + temporary.string());
    }
  }
  std::filesystem::rename(temporary, absolute);
}

bool RunPromptBatch(const Arguments& arguments, qwen35::dflash::GraphExecutor& executor,
                    const qwen35::dflash::GenerationOptions& options, double load_ms) {
  const auto directory = std::filesystem::path(arguments.output.string() + ".cases");
  if (std::filesystem::exists(arguments.output) || std::filesystem::is_symlink(arguments.output) ||
      std::filesystem::exists(directory) || std::filesystem::is_symlink(directory))
    throw std::invalid_argument("batch output and cases directory must be new");
  std::filesystem::create_directories(directory);
  struct Record {
    std::optional<BenchmarkResult> ordinary;
    std::optional<PairedBenchmarkResult> paired;
    std::string error;
    std::string failure_stage;
    bool not_run = false;
    double elapsed_ms = 0;
  };
  std::vector<Record> records(arguments.prompt_batch.size());
  const auto elapsed = [](const auto& start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  };
  const auto ordinary = qwen35::dflash::GenerationMode::kOrdinary;
  const auto dflash = qwen35::dflash::GenerationMode::kDFlash;
  for (std::size_t i = 0; i < records.size(); ++i) {
    const auto& item = arguments.prompt_batch[i];
    std::cerr << "[prompt-batch] " << item.id << " start mode="
              << (arguments.mode == "dflash" ? "dflash" : arguments.low_memory ? "ordinary" : "paired") << '\n';
    const auto start = std::chrono::steady_clock::now();
    try {
      if (arguments.mode == "dflash") {
        auto result = qwen35::dflash::Benchmark(executor, item.tokens, dflash, options,
                                               arguments.warmup, arguments.repetitions);
        records[i].paired = PairedBenchmarkResult{BenchmarkResult{}, std::move(result), 0, 0};
      } else if (arguments.low_memory) {
        records[i].ordinary = qwen35::dflash::Benchmark(executor, item.tokens, ordinary, options,
                                                       arguments.warmup, arguments.repetitions);
        std::ostringstream saved;
        WriteBenchmark(saved, *records[i].ordinary);
        AtomicWrite(directory / (item.id + ".ordinary.json"), saved.str());
      } else {
        records[i].paired = qwen35::dflash::BenchmarkPair(executor, item.tokens, options,
                                                        arguments.warmup, arguments.repetitions);
      }
    } catch (qwen35::dflash::PairedBenchmarkMismatch& error) {
      records[i].error = error.what();
      records[i].failure_stage = "ordinary_dflash_parity";
      records[i].paired = error.TakeResult();
      std::cerr << "[prompt-batch] " << item.id << " FAIL: " << error.what() << '\n';
    } catch (const std::exception& error) {
      records[i].error = error.what();
      records[i].failure_stage = arguments.mode == "dflash" ? "dflash_benchmark" :
          arguments.low_memory ? "ordinary_benchmark" : "paired_benchmark";
      std::cerr << "[prompt-batch] " << item.id << " FAIL: " << error.what() << '\n';
    }
    records[i].elapsed_ms = elapsed(start);
    if (arguments.check_prefill_prefix)
      dynamic_cast<qwen35::dflash::AclChunkExecutor&>(executor).SamplePromptMemory(item.id);
  }
  double unload_ms = 0;
  std::string batch_error;
  if (arguments.low_memory && arguments.mode == "paired") {
    auto& chunk = dynamic_cast<qwen35::dflash::AclChunkExecutor&>(executor);
    auto start = std::chrono::steady_clock::now();
    std::string switching_stage = "mode_switch_unload";
    try {
      chunk.UnloadModels();
      unload_ms = elapsed(start);
      start = std::chrono::steady_clock::now();
      switching_stage = "load_dflash";
      chunk.LoadMode("dflash");
      load_ms += elapsed(start);
    } catch (const std::exception& error) {
      if (switching_stage == "load_dflash") load_ms += elapsed(start);
      else unload_ms = elapsed(start);
      batch_error = error.what();
      std::cerr << "[prompt-batch] " << switching_stage << " FAIL: " << batch_error << '\n';
      for (auto& record : records) {
        if (!record.error.empty()) continue;
        record.error = batch_error;
        record.failure_stage = switching_stage;
        record.not_run = true;
      }
    }
    for (std::size_t i = 0; i < records.size(); ++i) {
      if (!records[i].error.empty()) continue;
      const auto& item = arguments.prompt_batch[i];
      std::cerr << "[prompt-batch] " << item.id << " start mode=dflash\n";
      start = std::chrono::steady_clock::now();
      try {
        auto result = qwen35::dflash::Benchmark(executor, item.tokens, dflash, options,
                                               arguments.warmup, arguments.repetitions);
        records[i].paired = qwen35::dflash::PairBenchmarks(std::move(*records[i].ordinary), std::move(result));
      } catch (qwen35::dflash::PairedBenchmarkMismatch& error) {
        records[i].error = error.what();
        records[i].failure_stage = "ordinary_dflash_parity";
        records[i].paired = error.TakeResult();
        std::cerr << "[prompt-batch] " << item.id << " FAIL: " << error.what() << '\n';
      } catch (const std::exception& error) {
        records[i].error = error.what();
        records[i].failure_stage = "dflash_benchmark";
        std::cerr << "[prompt-batch] " << item.id << " FAIL: " << error.what() << '\n';
      }
      records[i].elapsed_ms += elapsed(start);
    }
  }
  bool ok = true, drift_observed = false;
  std::ostringstream cases;
  for (std::size_t i = 0; i < records.size(); ++i) {
    const auto& item = arguments.prompt_batch[i];
    auto& record = records[i];
    const bool pass = record.error.empty() && record.paired.has_value();
    const char* status = pass ? (
        record.paired->ordinary.repeatable && record.paired->dflash.repeatable
        ? "PASS" : "PASS_WITH_OBSERVATIONS") : record.not_run ? "NOT_RUN" : "FAIL";
    if (record.paired) drift_observed = drift_observed ||
        !record.paired->ordinary.repeatable || !record.paired->dflash.repeatable;
    ok = ok && pass;
    auto single = arguments;
    single.prompt_token_ids = item.tokens;
    single.output = directory / (item.id + ".json");
    std::ostringstream report;
    if (record.paired) {
      // Shared model-load accounting belongs to the batch index, not every prompt.
      WriteReport(report, single, executor, 0, record.elapsed_ms, *record.paired, 0, record.error);
    } else {
      report << "{\"schema_version\":1,\"status\":\"" << status
             << "\",\"failure_stage\":\"" << JsonEscape(record.failure_stage)
             << "\",\"error\":\"" << JsonEscape(record.error)
             << "\",\"ordinary_parity\":{\"status\":\"NOT_RUN\"},\"formal_latency_evidence\":false";
      if (record.ordinary) {
        report << ",\"cpu_fallback\":false,\"device_id\":" << arguments.device_id
               << ",\"model\":{\"sha256\":\"" << arguments.model_sha256
               << "\"},\"prompt_token_ids\":";
        WriteTokenIds(report, item.tokens);
        report << ",\"eos_token_ids\":";
        WriteTokenIds(report, arguments.eos_token_ids);
        report << ",\"ordinary\":";
        WriteBenchmark(report, *record.ordinary);
      }
      report << '}';
    }
    AtomicWrite(single.output, report.str());
    if (i) cases << ',';
    cases << "{\"id\":\"" << item.id << "\",\"status\":\"" << status
          << "\",\"report\":\"" << JsonEscape(std::filesystem::absolute(single.output).string()) << "\"}";
    std::cerr << "[prompt-batch] " << item.id << ' ' << status << '\n';
  }
  const bool fake = std::string(QWEN35_DFLASH_RUNNER_VERSION).find("fake-acl") != std::string::npos;
  std::ostringstream report;
  report << std::setprecision(17) << "{\"schema_version\":1,\"status\":\""
         << (ok ? (drift_observed ? "PASS_WITH_OBSERVATIONS" : "PASS") : "FAIL")
         << "\",\"runner_version\":\"" << JsonEscape(QWEN35_DFLASH_RUNNER_VERSION)
         << "\",\"fake_acl\":" << (fake ? "true" : "false")
         << ",\"prompt_batch_sha256\":\"" << arguments.prompt_batch_sha256
         << "\",\"model_sha256\":\"" << arguments.model_sha256
         << "\",\"models_reused_across_prompts\":true,\"low_memory\":" << (arguments.low_memory ? "true" : "false")
         << ",\"dflash_speculation_policy\":\"always_on\""
         << ",\"order\":\"" << (arguments.mode == "dflash" ? "DFlash only; ordinary baseline external" :
             arguments.low_memory ? "all ordinary prompts then all DFlash prompts" : "paired ordinary/DFlash per prompt")
         << "\",\"startup_ms\":{\"acl_and_model_load\":" << load_ms << ",\"mode_switch_unload\":" << unload_ms
         << "},\"cases\":[" << cases.str() << ']';
  if (!batch_error.empty()) report << ",\"error\":\"" << JsonEscape(batch_error) << '"';
  if (arguments.check_prefill_prefix && ok) {
    const auto n = arguments.check_prefill_prefix;
    const auto item = std::find_if(arguments.prompt_batch.begin(), arguments.prompt_batch.end(),
        [&](const auto& x) { return x.tokens.size() >= n; });
    std::vector<std::int64_t> prefix(item->tokens.begin(), item->tokens.begin()+n);
    auto& chunk = dynamic_cast<qwen35::dflash::AclChunkExecutor&>(executor);
    const auto result = chunk.CheckPrefillPrefix(prefix, arguments.pad_token_id);
    report << ",\"prefill_check\":{\"prompt\":\"" << JsonEscape(item->id)
           << "\",\"rows\":" << n << ",\"result\":" << result << '}';
  }
  report << '}';
  dynamic_cast<qwen35::dflash::AclChunkExecutor&>(executor).Close();
  AtomicWrite(arguments.output, report.str());
  std::cout << report.str() << '\n';
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc > 1 && std::string(argv[1]) == "--matmul-probe")
      return qwen35::dflash::RunMatmulProbe(argc, argv);
    const Arguments arguments = ParseArguments(argc, argv);
    if (!std::filesystem::is_regular_file(arguments.model)) {
      throw std::runtime_error("OM file does not exist: " + arguments.model.string());
    }
    const std::string actual_hash = qwen35::dflash::Sha256File(arguments.model);
    if (actual_hash != arguments.model_sha256) {
      throw std::runtime_error("OM SHA-256 differs from --model-sha256");
    }

    const auto load_start = std::chrono::steady_clock::now();
    std::unique_ptr<qwen35::dflash::GraphExecutor> executor;
    if (arguments.model_kind == "chunk") {
      std::vector<std::size_t> lengths;
      for (const auto& item : arguments.prompt_batch) lengths.push_back(item.tokens.size());
      if (arguments.check_prefill_prefix) lengths.push_back(1);  // An arbitrary diagnostic tail can use M64.
      if (lengths.empty() && !arguments.prompt_token_ids.empty()) lengths.push_back(arguments.prompt_token_ids.size());
      executor = std::make_unique<qwen35::dflash::AclChunkExecutor>(
          arguments.model, arguments.device_id,
          arguments.low_memory && arguments.mode == "paired" ? "ordinary" : arguments.mode,
          arguments.debug_draft_workspace != "private",
          qwen35::dflash::AclChunkExecutor::WorkspacePages::kPlanDefault, lengths);
    } else {
      executor = std::make_unique<qwen35::dflash::AclExecutor>(arguments.model, arguments.device_id);
    }
    const auto load_end = std::chrono::steady_clock::now();
    qwen35::dflash::GenerationOptions options;
    options.pad_token_id = arguments.pad_token_id;
    options.max_new_tokens = arguments.max_new_tokens;
    options.max_draft_tokens = arguments.max_draft_tokens;
    options.eos_token_ids = arguments.eos_token_ids;
    options.trace_rounds = arguments.trace_rounds;
    if (!arguments.prompt_batch.empty()) {
      if (!arguments.capture_draft_head.empty())
        dynamic_cast<qwen35::dflash::AclChunkExecutor&>(*executor).StartDraftHeadCapture(arguments.capture_draft_head);
      return RunPromptBatch(arguments, *executor, options,
          std::chrono::duration<double, std::milli>(load_end - load_start).count()) ? 0 : 1;
    }
    if (arguments.debug_draft_replay) {
      auto& chunk = dynamic_cast<qwen35::dflash::AclChunkExecutor&>(*executor);
      const auto output = std::filesystem::absolute(arguments.output);
      std::filesystem::create_directories(output.parent_path());
      auto result = chunk.DebugDraftReplay(
          arguments.prompt_token_ids, arguments.pad_token_id, arguments.max_draft_tokens,
          arguments.debug_draft_replay, output.string() + ".replay", arguments.debug_draft_inputs);
      result.second.pop_back();
      const bool fake = std::string(QWEN35_DFLASH_RUNNER_VERSION).find("fake-acl") != std::string::npos;
      result.second += ",\"runner_version\":\"" + JsonEscape(QWEN35_DFLASH_RUNNER_VERSION) +
          "\",\"model_sha256\":\"" + arguments.model_sha256 +
          "\",\"device_id\":" + std::to_string(arguments.device_id) +
          ",\"fake_acl\":" + (fake ? "true" : "false") + "}";
      chunk.Close();
      AtomicWrite(output, result.second);
      std::cout << result.second << '\n';
      return result.first ? 0 : 1;
    }
    if (!arguments.profile.stage.empty()) {
      auto& chunk = dynamic_cast<qwen35::dflash::AclChunkExecutor&>(*executor);
      auto report = qwen35::dflash::ProfileChunk(chunk, arguments.prompt_token_ids, options, arguments.profile);
      report.pop_back();
      report += ",\"runner_version\":\"" + JsonEscape(QWEN35_DFLASH_RUNNER_VERSION) +
          "\",\"model_sha256\":\"" + arguments.model_sha256 + "\"}";
      chunk.Close();
      AtomicWrite(arguments.output, report);
      std::cout << report << '\n';
      return 0;
    }
    const auto benchmark_start = std::chrono::steady_clock::now();
    if (arguments.mode != "paired") {
      const auto mode = arguments.mode == "dflash" ? qwen35::dflash::GenerationMode::kDFlash : qwen35::dflash::GenerationMode::kOrdinary;
      const auto result = qwen35::dflash::Benchmark(*executor, arguments.prompt_token_ids, mode, options, arguments.warmup, arguments.repetitions);
      std::ostringstream report;
      report << std::setprecision(17) << "{\"schema_version\":1,\"status\":\"" << BenchmarkStatus(result)
             << "\",\"scope\":\"single-mode execution; no ordinary parity claim\",\"runner_version\":\""
             << JsonEscape(QWEN35_DFLASH_RUNNER_VERSION) << "\",\"model_kind\":\"" << arguments.model_kind
             << "\",\"cpu_fallback\":false,\"device_id\":" << arguments.device_id
             << ",\"model_sha256\":\"" << arguments.model_sha256 << "\",\"prompt_token_ids\":";
      WriteTokenIds(report, arguments.prompt_token_ids);
      report << ",\"ordinary_parity\":{\"status\":\"NOT_RUN\"},\"benchmark\":";
      WriteBenchmark(report, result);
      report << '}';
      if (auto* chunk = dynamic_cast<qwen35::dflash::AclChunkExecutor*>(executor.get())) chunk->Close();
      AtomicWrite(arguments.output, report.str());
      std::cout << report.str() << '\n';
      return 0;
    }
    PairedBenchmarkResult result;
    std::string parity_error;
    double reload_ms = 0, unload_ms = 0;
    try {
      if (arguments.low_memory) {
        auto ordinary = qwen35::dflash::Benchmark(
            *executor, arguments.prompt_token_ids, qwen35::dflash::GenerationMode::kOrdinary,
            options, arguments.warmup, arguments.repetitions);
        const auto unload_start = std::chrono::steady_clock::now();
        auto& chunk = dynamic_cast<qwen35::dflash::AclChunkExecutor&>(*executor);
        chunk.UnloadModels();
        const auto reload_start = std::chrono::steady_clock::now();
        unload_ms = std::chrono::duration<double, std::milli>(reload_start - unload_start).count();
        chunk.LoadMode("dflash");
        reload_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - reload_start).count();
        auto dflash = qwen35::dflash::Benchmark(
            *executor, arguments.prompt_token_ids, qwen35::dflash::GenerationMode::kDFlash,
            options, arguments.warmup, arguments.repetitions);
        result = qwen35::dflash::PairBenchmarks(std::move(ordinary), std::move(dflash));
      } else {
        result = qwen35::dflash::BenchmarkPair(*executor, arguments.prompt_token_ids,
            options, arguments.warmup, arguments.repetitions);
      }
    } catch (qwen35::dflash::PairedBenchmarkMismatch& error) {
      parity_error = error.what();
      result = error.TakeResult();
      std::cerr << "qwen35_dflash_acl_runner: " << parity_error << '\n';
    }
    const auto benchmark_end = std::chrono::steady_clock::now();
    const double load_ms =
        std::chrono::duration<double, std::milli>(load_end - load_start).count() + reload_ms;
    const double benchmark_ms =
        std::chrono::duration<double, std::milli>(
            benchmark_end - benchmark_start)
            .count() - reload_ms - unload_ms;
    std::ostringstream report;
    WriteReport(report, arguments, *executor, load_ms, benchmark_ms, result, unload_ms, parity_error);
    if (auto* chunk = dynamic_cast<qwen35::dflash::AclChunkExecutor*>(executor.get())) chunk->Close();
    AtomicWrite(arguments.output, report.str());
    std::cout << report.str() << '\n';
    return parity_error.empty() ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "qwen35_dflash_acl_runner: " << error.what() << '\n';
    return 1;
  }
}
