#pragma once
#include <acl/acl.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace qwen35::dflash {

// The device allocations are borrowed until after this model is unloaded.
inline aclError LoadWithExternalWeights(const char* path, void* work, size_t work_bytes,
                                        size_t count, const char* const* names,
                                        void* const* addresses, const size_t* sizes,
                                        uint32_t* id, std::string& operation) {
  if (!count) {
    operation = work ? "aclmdlLoadFromFileWithMem" : "aclmdlLoadFromFile";
    return work ? aclmdlLoadFromFileWithMem(path, id, work, work_bytes, nullptr, 0)
                : aclmdlLoadFromFile(path, id);
  }
  operation = "aclmdlCreateConfigHandle";
  std::unique_ptr<aclmdlConfigHandle, decltype(&aclmdlDestroyConfigHandle)> config(
      aclmdlCreateConfigHandle(), aclmdlDestroyConfigHandle);
  if (!config) return ACL_ERROR_INVALID_PARAM;
  const size_t type = work ? ACL_MDL_LOAD_FROM_FILE_WITH_MEM : ACL_MDL_LOAD_FROM_FILE;
  auto set = [&](aclmdlConfigAttr attr, const auto& value, const char* label) {
    operation = label;
    return aclmdlSetConfigOpt(config.get(), attr, &value, sizeof(value));
  };
  auto rc = set(ACL_MDL_LOAD_TYPE_SIZET, type, "load type");
  if (rc != ACL_SUCCESS) return rc;
  rc = set(ACL_MDL_PATH_PTR, path, "OM path");
  if (rc != ACL_SUCCESS) return rc;
  if (work) {
    rc = set(ACL_MDL_WORKSPACE_ADDR_PTR, work, "shared workspace address");
    if (rc != ACL_SUCCESS) return rc;
    rc = set(ACL_MDL_WORKSPACE_SIZET, work_bytes, "shared workspace bytes");
    if (rc != ACL_SUCCESS) return rc;
  }
  for (size_t i = 0; i < count; ++i) {
    operation = std::string("aclmdlSetExternalWeightAddress ") + names[i];
    rc = aclmdlSetExternalWeightAddress(config.get(), names[i], addresses[i], sizes[i]);
    if (rc != ACL_SUCCESS) return rc;
  }
  operation = "aclmdlLoadWithConfig";
  return aclmdlLoadWithConfig(config.get(), id);
}
}  // namespace qwen35::dflash
