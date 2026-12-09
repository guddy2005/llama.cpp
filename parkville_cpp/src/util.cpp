#include "util.h"

#include <cctype>
#include <fstream>
#include <iostream>
#include <sstream>
#include <sys/stat.h>
#ifdef _WIN32
#include <direct.h>
#endif

namespace pk {

std::string to_lower(const std::string& s) {
    std::string out = s;
    for (auto& c : out)
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    return out;
}

std::string to_upper_ascii(const std::string& s) {
    std::string out = s;
    for (auto& c : out)
        if (c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
    return out;
}

std::string trim(const std::string& s) {
    return trim_copy(s);
}

std::string trim_copy(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

bool starts_with(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() &&
           s.compare(0, prefix.size(), prefix) == 0;
}

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool contains(const std::string& haystack, const std::string& needle) {
    return haystack.find(needle) != std::string::npos;
}

std::vector<std::string> split(const std::string& s, char delim) {
    std::vector<std::string> out;
    std::string cur;
    std::istringstream in(s);
    while (std::getline(in, cur, delim)) out.push_back(cur);
    if (!s.empty() && s.back() == delim) out.emplace_back();
    return out;
}

std::string join(const std::vector<std::string>& parts,
                 const std::string& sep) {
    std::string out;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i) out += sep;
        out += parts[i];
    }
    return out;
}

std::string join(const std::vector<std::string>& parts, const char* sep) {
    return join(parts, std::string(sep));
}

bool contains_word(const std::string& haystack, const std::string& needle) {
    if (needle.empty()) return false;
    size_t pos = 0;
    while ((pos = haystack.find(needle, pos)) != std::string::npos) {
        bool left_ok = pos == 0 ||
            !(isalnum((unsigned char)haystack[pos - 1]) || haystack[pos - 1] == '_');
        size_t end = pos + needle.size();
        bool right_ok = end >= haystack.size() ||
            !(isalnum((unsigned char)haystack[end]) || haystack[end] == '_');
        if (left_ok && right_ok) return true;
        pos += needle.size();
    }
    return false;
}

Regex::Regex(const std::string& pattern, bool icase) : pattern(pattern) {
    try {
        auto flags = std::regex::ECMAScript;
        if (icase) flags |= std::regex::icase;
        re_ = std::regex(pattern, flags);
        valid_ = true;
    } catch (const std::regex_error& e) {
        valid_ = false;
        std::cerr << "[INVALID REGEX] " << e.what() << " | code=" << e.code() << " | pattern=" << pattern << std::endl;
    }
}

bool Regex::search(const std::string& text, std::smatch* m) const {
    if (!valid_) return false;
    if (m) return std::regex_search(text, *m, re_);
    return std::regex_search(text, re_);
}

bool Regex::match(const std::string& text, std::smatch* m) const {
    if (!valid_) return false;
    if (m) return std::regex_match(text, *m, re_);
    return std::regex_match(text, re_);
}

std::vector<std::string> Regex::groups(const std::string& text) const {
    std::vector<std::string> out;
    std::smatch m;
    if (!search(text, &m)) return out;
    for (size_t i = 1; i < m.size(); ++i)
        out.push_back(m[i].matched ? m[i].str() : "");
    return out;
}

std::string Regex::sub(const std::string& replacement,
                       const std::string& text) const {
    if (!valid_) return text;
    return std::regex_replace(text, re_, replacement);
}

bool any_match(const std::vector<Regex>& patterns, const std::string& text,
               std::smatch* m) {
    for (const auto& p : patterns)
        if (p.search(text, m)) return true;
    return false;
}

std::string regex_escape(const std::string& s) {
    static const std::string special = R"(\.^$|?*+()[]{}-)";
    std::string out;
    for (char c : s) {
        if (special.find(c) != std::string::npos) out += '\\';
        out += c;
    }
    return out;
}

bool file_exists(const std::string& path) {
    struct stat st {};
    return stat(path.c_str(), &st) == 0;
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open file: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

bool ensure_dir(const std::string& path) {
    if (path.empty()) return true;
    std::string cur;
    for (char c : path) {
        cur += c;
        if (c == '/' || c == '\\' || cur.size() == path.size()) {
            std::string part = cur;
            while (!part.empty() && (part.back() == '/' || part.back() == '\\'))
                part.pop_back();
            if (!part.empty()) {
                struct stat st {};
                if (stat(part.c_str(), &st) != 0) {
                    #ifdef _WIN32
                    if (_mkdir(part.c_str()) != 0 && errno != EEXIST)
#else
                    if (mkdir(part.c_str(), 0755) != 0 && errno != EEXIST)
#endif
                        return false;
                }
            }
        }
    }
    return true;
}

}  // namespace pk

namespace pk {
std::string replace_all(std::string s, const std::string& from,
                        const std::string& to) {
    if (from.empty()) return s;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}
}  // namespace pk
