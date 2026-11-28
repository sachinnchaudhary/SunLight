#include "metadata/http.h"

#include <sys/socket.h>
#include <sys/types.h>

#include <cctype>
#include <cerrno>
#include <charconv> 


namespace sunlight::metadata::http {  

    namespace {  
     constexpr size_t kMaxHead = 16 * 1024;  

     int HexValue(char c) {  
       if (c >= '0' && c <= '9') return c - '0';
       if (c >= 'a' && c <= 'f') return c - 'a' + 10;
       if (c >= 'A' && c <= 'F') return c - 'A' + 10;
       return -1;
     }

     bool HeaderIs(std::string_view line, std::string_view name) {  
        if (line.size() <= name.size() || line[name.size()] != ':') return false; 
        for (size_t i = 0; i < name.size(); ++i) { 
            if (std::tolower(static_cast<unsigned char>(line[i])) !=
            std::tolower(static_cast<unsigned char>(name[i]))) {
            return false;
        }
     }
     return true;  
    }
}

std::string UrlEncode(std::string_view s) {  
  static const char* kHex = "0123456789ABCDEF";
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
      out.push_back(static_cast<char>(c));
    } else {
      out.push_back('%');
      out.push_back(kHex[c >> 4]);
      out.push_back(kHex[c & 0xF]);
    }
  }
  return out;
}

bool UrlDecode(std::string_view s, std::string* out) {  
    out->clear();  
    for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] != '%') {
      out->push_back(s[i]);
      continue;
    }
    if (i + 2 >= s.size()) return false;
    const int hi = HexValue(s[i + 1]);
    const int lo = HexValue(s[i + 2]);
    if (hi < 0 || lo < 0) return false;
    out->push_back(static_cast<char>((hi << 4) | lo));
    i += 2;
  }
  return true;
}

bool WriteAll(int fd, std::string_view data) {
  while (!data.empty()) {
    ssize_t n = ::send(fd, data.data(), data.size(), MSG_NOSIGNAL);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    data.remove_prefix(static_cast<size_t>(n));
  }
  return true;
}

bool ReadMessage(int fd, size_t max_body, Message* out) {
  std::string buf;
  char chunk[4096];

  // 1. Read until the blank line that ends the head.
  size_t head_end = std::string::npos;
  while ((head_end = buf.find("\r\n\r\n")) == std::string::npos) {
    if (buf.size() > kMaxHead) return false;
    ssize_t n = ::recv(fd, chunk, sizeof(chunk), 0);
    if (n == 0) return false;  // closed before a full head
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    buf.append(chunk, static_cast<size_t>(n));
  }
   // 2. Parse the start line and Content-Length.
  const std::string_view head(buf.data(), head_end);
  const size_t first_eol = head.find("\r\n");
  out->start_line = std::string(head.substr(0, first_eol));
  size_t content_length = 0;
  size_t pos = first_eol;
  while (pos != std::string_view::npos && pos < head.size()) {
    const size_t start = pos + 2;
    const size_t eol = head.find("\r\n", start);
    const std::string_view line =
        head.substr(start, eol == std::string_view::npos ? std::string_view::npos : eol - start);
    if (HeaderIs(line, "Content-Length")) {
      std::string_view v = line.substr(line.find(':') + 1);
      while (!v.empty() && v.front() == ' ') v.remove_prefix(1);
      auto [p, ec] = std::from_chars(v.data(), v.data() + v.size(), content_length);
      if (ec != std::errc() || p != v.data() + v.size()) return false;
    }
    pos = eol;
  }
  if (content_length > max_body) return false;

  // 3. The body: whatever came after the head, plus the rest from the socket.
  out->body = buf.substr(head_end + 4);
  while (out->body.size() < content_length) {
    ssize_t n = ::recv(fd, chunk, sizeof(chunk), 0);
    if (n == 0) return false;
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    out->body.append(chunk, static_cast<size_t>(n));
  }
  if (out->body.size() > content_length) out->body.resize(content_length);
  return true;
}

int ParseStatusCode(const std::string& status_line) {
  // "HTTP/1.1 200 OK"
  const size_t sp = status_line.find(' ');
  if (sp == std::string::npos || sp + 4 > status_line.size()) return -1;
  int code = 0;
  auto [p, ec] = std::from_chars(status_line.data() + sp + 1, status_line.data() + sp + 4, code);
  if (ec != std::errc() || p != status_line.data() + sp + 4) return -1;
  return code;
}

} 


