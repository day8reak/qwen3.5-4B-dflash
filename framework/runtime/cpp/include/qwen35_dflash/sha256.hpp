#pragma once

#include <filesystem>
#include <functional>
#include <string>
#include <string_view>

namespace qwen35::dflash {

std::string Sha256(std::string_view value);
std::string Sha256File(const std::filesystem::path& path);
std::string Sha256FileBlocks(const std::filesystem::path& path,
                            const std::function<void(std::string_view)>& consume);

}  // namespace qwen35::dflash
