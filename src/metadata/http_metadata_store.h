#pragma once

#include <cstdint>
#include <string>

#include "metadata/metadata_store.h"

namespace sunlight::metadata {

class HttpMetadataStore final : public MetadataStore {
 public:
  // endpoint: "host:port" of a MetadataServer.
  explicit HttpMetadataStore(std::string endpoint, int timeout_ms = 3000);

  Status Put(const std::string& key, const std::string& value) override;
  Status Get(const std::string& key, std::string* value) override;
  Status Remove(const std::string& key) override;

 private:
  // Sends one request, returns the HTTP status code and response body.
  Status Call(const char* method, const std::string& key, const std::string& body,
              int* code, std::string* response) const;

  std::string endpoint_;
  int timeout_ms_;
};

}  
