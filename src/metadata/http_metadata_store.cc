#include "metadata/http_metadata_store.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <charconv>
#include <cstring>

#include "metadata/http.h"

namespace sunlight::metadata {

namespace {

constexpr size_t kMaxValue = 16 * 1024 * 1024;

// "127.0.0.1:2379" -> sockaddr_in (IPv4).
bool ParseEndpoint(const std::string& ep, sockaddr_in* out) {
  const size_t colon = ep.rfind(':');
  if (colon == std::string::npos) return false;
  unsigned port = 0;
  const char* first = ep.data() + colon + 1;
  const char* last = ep.data() + ep.size();
  auto [ptr, ec] = std::from_chars(first, last, port);
  if (ec != std::errc() || ptr != last || port == 0 || port > 65535) return false;
  std::memset(out, 0, sizeof(*out));
  out->sin_family = AF_INET;
  out->sin_port = htons(static_cast<uint16_t>(port));
  return inet_pton(AF_INET, ep.substr(0, colon).c_str(), &out->sin_addr) == 1;
}

struct FdGuard {
  int fd;
  ~FdGuard() {
    if (fd >= 0) close(fd);
  }
};

}  

HttpMetadataStore::HttpMetadataStore(std::string endpoint, int timeout_ms)
    : endpoint_(std::move(endpoint)), timeout_ms_(timeout_ms) {}

Status HttpMetadataStore::Call(const char* method, const std::string& key,
                               const std::string& body, int* code,
                               std::string* response) const {
  sockaddr_in addr;
  if (!ParseEndpoint(endpoint_, &addr)) {
    return Status::InvalidArgument("bad metadata endpoint: " + endpoint_);
  }
  FdGuard sock{socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0)};
  if (sock.fd < 0) return Status::TransportError("socket failed");
  timeval tv{};
  tv.tv_sec = timeout_ms_ / 1000;
  tv.tv_usec = (timeout_ms_ % 1000) * 1000;
  setsockopt(sock.fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  setsockopt(sock.fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
  if (connect(sock.fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    return Status::TransportError("cannot reach metadata server at " + endpoint_);
  }

  const std::string req = std::string(method) + " /metadata?key=" + http::UrlEncode(key) +
                          " HTTP/1.1\r\nHost: " + endpoint_ +
                          "\r\nContent-Length: " + std::to_string(body.size()) +
                          "\r\nConnection: close\r\n\r\n" + body;
  if (!http::WriteAll(sock.fd, req)) {
    return Status::TransportError("metadata request write failed");
  }

  http::Message resp;
  if (!http::ReadMessage(sock.fd, kMaxValue, &resp)) {
    return Status::TransportError("metadata response read failed");
  }
  *code = http::ParseStatusCode(resp.start_line);
  if (*code < 0) return Status::TransportError("malformed metadata response");
  *response = std::move(resp.body);
  return Status::OK();
}

Status HttpMetadataStore::Put(const std::string& key, const std::string& value) {
  int code = 0;
  std::string resp;
  Status s = Call("PUT", key, value, &code, &resp);
  if (!s.ok()) return s;
  return code == 200 ? Status::OK()
                     : Status::Internal("metadata PUT failed: HTTP " + std::to_string(code));
}

Status HttpMetadataStore::Get(const std::string& key, std::string* value) {
  int code = 0;
  std::string resp;
  Status s = Call("GET", key, "", &code, &resp);
  if (!s.ok()) return s;
  if (code == 404) return Status::NotFound("metadata key not found: " + key);
  if (code != 200) return Status::Internal("metadata GET failed: HTTP " + std::to_string(code));
  *value = std::move(resp);
  return Status::OK();
}

Status HttpMetadataStore::Remove(const std::string& key) {
  int code = 0;
  std::string resp;
  Status s = Call("DELETE", key, "", &code, &resp);
  if (!s.ok()) return s;
  if (code == 404) return Status::NotFound("metadata key not found: " + key);
  return code == 200 ? Status::OK()
                     : Status::Internal("metadata DELETE failed: HTTP " + std::to_string(code));
}

} 
