#pragma once 

#include <cstddef>
#include <string>
#include <string_view>  

namespace sunlight::metadata::http {  
    std::string UrlEncode(std::string_view s);  
    bool UrlDecode(std::string_view s, std::string* out);  

    struct Message {  
        std::string start_line;  
        std::string body;  
    };  
    bool ReadMessage(int fd, size_t max_body, Message* out);  
    bool WriteAll(int fd, std::string_view data);  
    int ParseStatusCode(const std::string& status_line);  
}

