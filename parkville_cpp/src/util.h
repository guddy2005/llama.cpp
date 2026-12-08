#pragma once

#include <regex>
#include <string>
#include <vector>

namespace pk {

// UTF-8 aware lowercase (handles ASCII + Devanagari block correctly
// because Devanagari has no case; non-ASCII bytes pass through).
std::string to_lower(const std::string& s);
std::string to_upper_ascii(const std::string& s);
std::string trim(const std::string& s);
std::string trim_copy(const std::string& s);
bool starts_with(const std::string& s, const std::string& prefix);
bool ends_with(const std::string& s, const std::string& suffix);
bool contains(const std::string& haystack, const std::string& needle);
std::vector<std::string> split(const std::string& s, char delim);
std::string join(const std::vector<std::string>& parts,
                 const std::string& sep);
std::string join(const std::vector<std::string>& parts, const char* sep);
std::string replace_all(std::string s, const std::string& from,
                        const std::string& to);

// True if `needle` occurs in `haystack` on an ASCII word boundary.
bool contains_word(const std::string& haystack, const std::string& needle);

// Case-insensitive regex wrapper. ECMAScript grammar, matching Python's
// `re.IGNORECASE` for ASCII; Devanagari literals are matched verbatim.
class Regex {
public:
    Regex() = default;
    Regex(const std::string& pattern, bool icase = true);
    bool valid() const { return valid_; }
    bool search(const std::string& text, std::smatch* m = nullptr) const;
    bool match(const std::string& text, std::smatch* m = nullptr) const;
    std::vector<std::string> groups(const std::string& text) const;
    // regex_replace all matches; returns text unchanged when invalid
    std::string sub(const std::string& replacement,
                    const std::string& text) const;
    std::string pattern;

private:
    std::regex re_;
    bool valid_ = false;
};

// Convenience: does any pattern in the list match?
bool any_match(const std::vector<Regex>& patterns, const std::string& text,
               std::smatch* m = nullptr);

// Python `re` compat: \w in Python (unicode) is approximated. For our
// patterns ASCII \w plus explicit Devanagari ranges is equivalent.
std::string regex_escape(const std::string& s);

// Simple glob-free file existence check.
bool file_exists(const std::string& path);

// Read whole file as UTF-8 string. Throws std::runtime_error on failure.
std::string read_file(const std::string& path);

// Ensure directory exists (recursive). Best effort.
bool ensure_dir(const std::string& path);

}  // namespace pk
