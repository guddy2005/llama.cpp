#include "leads.h"

#include "util.h"

#include <cctype>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <random>
#include <sstream>

namespace pk {

const char* const LEAD_COLUMNS[] = {
    "lead_id", "customer_name", "phone", "lead_type", "customer_purpose",
    "budget", "property_requirement", "preferred_date", "preferred_time",
    "main_interest", "objections", "conversation_summary", "consent",
    "lead_status", "session_id", "timezone", "booking_status",
    "created_at",
};
const size_t LEAD_COLUMN_COUNT = sizeof(LEAD_COLUMNS) / sizeof(LEAD_COLUMNS[0]);

const char* const LEAD_TYPE_LABELS[][2] = {
    {"site_visit", "Site Visit"},
    {"sales_manager_call", "Sales Manager Call"},
};

namespace {
const char* lead_col(const Lead& l, const char* c) {
    std::string k = c;
    if (k == "lead_id") return l.lead_id.c_str();
    if (k == "customer_name") return l.customer_name.c_str();
    if (k == "phone") return l.phone.c_str();
    if (k == "lead_type") return l.lead_type.c_str();
    if (k == "customer_purpose") return l.customer_purpose.c_str();
    if (k == "budget") return l.budget.c_str();
    if (k == "property_requirement") return l.property_requirement.c_str();
    if (k == "preferred_date") return l.preferred_date.c_str();
    if (k == "preferred_time") return l.preferred_time.c_str();
    if (k == "main_interest") return l.main_interest.c_str();
    if (k == "objections") return l.objections.c_str();
    if (k == "conversation_summary") return l.conversation_summary.c_str();
    if (k == "consent") return l.consent.c_str();
    if (k == "lead_status") return l.lead_status.c_str();
    if (k == "session_id") return l.session_id.c_str();
    if (k == "timezone") return l.timezone.c_str();
    if (k == "booking_status") return l.booking_status.c_str();
    if (k == "created_at") return l.created_at.c_str();
    return "";
}
}  // namespace

json Lead::to_row() const {
    json row = json::object();
    for (size_t i = 0; i < LEAD_COLUMN_COUNT; ++i) {
        const char* c = LEAD_COLUMNS[i];
        row[c] = std::string(lead_col(*this, c));
    }
    return row;
}

Lead Lead::from_row(const std::map<std::string, std::string>& row) {
    Lead l;
    auto g = [&](const char* c) -> std::string {
        auto it = row.find(c);
        return it != row.end() ? it->second : "";
    };
    l.lead_id = g("lead_id");
    l.customer_name = g("customer_name");
    l.phone = g("phone");
    l.lead_type = g("lead_type").empty() ? "site_visit" : g("lead_type");
    l.customer_purpose = g("customer_purpose");
    l.budget = g("budget");
    l.property_requirement = g("property_requirement");
    l.preferred_date = g("preferred_date");
    l.preferred_time = g("preferred_time");
    l.main_interest = g("main_interest");
    l.objections = g("objections");
    l.conversation_summary = g("conversation_summary");
    l.consent = g("consent").empty() ? "yes" : g("consent");
    l.lead_status = g("lead_status").empty() ? "pending_confirmation" : g("lead_status");
    l.session_id = g("session_id");
    l.timezone = g("timezone").empty() ? "Asia/Kolkata" : g("timezone");
    l.booking_status = g("booking_status").empty() ? "pending_confirmation" : g("booking_status");
    l.created_at = g("created_at");
    l.duplicate = false;
    return l;
}

namespace {
// (?<!\d)\+?[\d][\d\s().\-]{8,17}\d(?!\d)
const Regex PHONE_CANDIDATE_RE(
    "(^|[^0-9])(\\+?[0-9][0-9\\s().\\-]{8,17}[0-9])([^0-9]|$)");
const Regex NON_DIGIT_RE("[^0-9]");
}  // namespace

std::string normalize_phone(const std::string& text) {
    if (text.empty()) return "";
    static const std::regex cand_re(PHONE_CANDIDATE_RE.pattern,
                                    std::regex::ECMAScript);
    std::string::const_iterator search_start = text.cbegin();
    std::smatch m;
    while (std::regex_search(search_start, text.cend(), m, cand_re)) {
        std::string cand = m[2].str();
        std::string digits;
        for (char c : cand) if (isdigit((unsigned char)c)) digits += c;
        if (digits.empty()) { search_start = m.suffix().first; continue; }
        while (starts_with(digits, "00")) digits = digits.substr(2);
        if (digits.empty()) { search_start = m.suffix().first; continue; }
        if (starts_with(digits, "91") && digits.size() == 12)
            digits = digits.substr(2);
        else if (digits[0] == '0' && digits.size() == 11)
            digits = digits.substr(1);
        if (digits.size() == 10 && digits[0] >= '6' && digits[0] <= '9')
            return digits;
        search_start = m.suffix().first;
    }
    return "";
}

std::string new_lead_id() {
    static std::mt19937_64 rng(std::random_device{}());
    static const char* hex = "0123456789ABCDEF";
    std::string out = "LD-";
    for (int i = 0; i < 10; ++i) out += hex[rng() & 0xF];
    return out;
}

// ---------------- MemoryLeadStore ----------------

Lead MemoryLeadStore::save(Lead lead) {
    std::string phone = normalize_phone(lead.phone);
    if (phone.empty()) throw std::runtime_error("invalid phone number");
    lead.phone = phone;
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& kv : leads_) {
        Lead& ex = kv.second;
        if (ex.phone == phone && ex.lead_type == lead.lead_type) {
            if (!lead.customer_name.empty()) ex.customer_name = lead.customer_name;
            if (!lead.preferred_date.empty()) ex.preferred_date = lead.preferred_date;
            if (!lead.preferred_time.empty()) ex.preferred_time = lead.preferred_time;
            if (!lead.conversation_summary.empty())
                ex.conversation_summary = lead.conversation_summary;
            ex.duplicate = true;
            return ex;
        }
    }
    if (lead.lead_id.empty()) lead.lead_id = new_lead_id();
    if (lead.created_at.empty()) lead.created_at = utcnow_iso();
    leads_[lead.lead_id] = lead;
    return lead;
}

bool MemoryLeadStore::get(const std::string& lead_id, Lead* out) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = leads_.find(lead_id);
    if (it == leads_.end()) return false;
    *out = it->second;
    return true;
}

std::vector<Lead> MemoryLeadStore::list() {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<Lead> out;
    for (auto& kv : leads_) out.push_back(kv.second);
    std::sort(out.begin(), out.end(),
              [](const Lead& a, const Lead& b) { return a.created_at < b.created_at; });
    return out;
}

#ifdef PARKVILLE_HAS_MYSQL
#include <mysql/mysql.h>

struct MySQLLeadStore::Impl {
    MYSQL* conn = nullptr;
    DbParams p;
    std::mutex mu;

    explicit Impl(const DbParams& params) : p(params) {
        mysql_library_init(0, nullptr, nullptr);
        ensure_schema();
    }
    ~Impl() { if (conn) mysql_close(conn); mysql_library_end(); }

    bool connect() {
        if (conn) {
            if (mysql_ping(conn) == 0) return true;
            mysql_close(conn); conn = nullptr;
        }
        conn = mysql_init(nullptr);
        if (!conn) return false;
        unsigned int t = 2;
        mysql_options(conn, MYSQL_OPT_CONNECT_TIMEOUT, &t);
        mysql_options(conn, MYSQL_SET_CHARSET_NAME, "utf8mb4");
        if (!mysql_real_connect(conn, p.host.c_str(), p.user.c_str(),
                                p.password.c_str(), p.database.c_str(),
                                p.port, nullptr, 0)) {
            mysql_close(conn); conn = nullptr;
            return false;
        }
        mysql_autocommit(conn, 1);
        return true;
    }

    std::string esc(const std::string& s) {
        std::string out;
        for (char c : s) {
            switch (c) {
                case '\0': out += "\\0"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\\': out += "\\\\"; break;
                case '\'': out += "\\'"; break;
                case '"': out += "\\\""; break;
                case 0x1a: out += "\\Z"; break;
                default: out += c;
            }
        }
        return out;
    }
    std::string q(const std::string& s) { return "'" + esc(s) + "'"; }

    void ensure_schema() {
        if (!connect()) return;
        const char* schema =
            "CREATE TABLE IF NOT EXISTS parkville_leads ("
            "lead_id VARCHAR(40) PRIMARY KEY,"
            "customer_name VARCHAR(255) NOT NULL DEFAULT '',"
            "phone VARCHAR(20) NOT NULL,"
            "lead_type VARCHAR(40) NOT NULL,"
            "customer_purpose VARCHAR(60) NOT NULL DEFAULT '',"
            "budget VARCHAR(60) NOT NULL DEFAULT '',"
            "property_requirement VARCHAR(255) NOT NULL DEFAULT '',"
            "preferred_date VARCHAR(60) NOT NULL DEFAULT '',"
            "preferred_time VARCHAR(60) NOT NULL DEFAULT '',"
            "main_interest VARCHAR(255) NOT NULL DEFAULT '',"
            "objections TEXT NULL,"
            "conversation_summary TEXT NULL,"
            "consent VARCHAR(10) NOT NULL DEFAULT 'yes',"
            "lead_status VARCHAR(30) NOT NULL DEFAULT 'pending_confirmation',"
            "session_id VARCHAR(64) NOT NULL DEFAULT '',"
            "timezone VARCHAR(40) NOT NULL DEFAULT 'Asia/Kolkata',"
            "booking_status VARCHAR(40) NOT NULL DEFAULT 'pending_confirmation',"
            "created_at DATETIME(6) NOT NULL,"
            "UNIQUE KEY uq_lead_phone_type (phone, lead_type),"
            "INDEX idx_created (created_at)"
            ") ENGINE=InnoDB DEFAULT CHARSET=utf8mb4";
        mysql_query(conn, schema);
        const char* alters[] = {
            "ALTER TABLE parkville_leads ADD COLUMN session_id VARCHAR(64) NOT NULL DEFAULT ''",
            "ALTER TABLE parkville_leads ADD COLUMN timezone VARCHAR(40) NOT NULL DEFAULT 'Asia/Kolkata'",
            "ALTER TABLE parkville_leads ADD COLUMN booking_status VARCHAR(40) NOT NULL DEFAULT 'pending_confirmation'",
        };
        for (const char* ddl : alters) mysql_query(conn, ddl);
    }

    std::vector<std::map<std::string, std::string>> query(
        const std::string& sql) {
        std::vector<std::map<std::string, std::string>> rows;
        for (int attempt = 0; attempt < 2; ++attempt) {
            std::lock_guard<std::mutex> lk(mu);
            if (!connect()) { if (attempt == 1) return rows; continue; }
            if (mysql_query(conn, sql.c_str()) != 0) {
                if (attempt == 1) return rows;
                mysql_close(conn); conn = nullptr; continue;
            }
            MYSQL_RES* res = mysql_store_result(conn);
            if (!res) return rows;
            unsigned int nf = mysql_num_fields(res);
            MYSQL_FIELD* fields = mysql_fetch_fields(res);
            MYSQL_ROW row;
            while ((row = mysql_fetch_row(res))) {
                unsigned long* lens = mysql_fetch_lengths(res);
                std::map<std::string, std::string> r;
                for (unsigned int i = 0; i < nf; ++i)
                    r[fields[i].name] = row[i] ? std::string(row[i], lens[i]) : "";
                rows.push_back(std::move(r));
            }
            mysql_free_result(res);
            return rows;
        }
        return rows;
    }

    bool exec(const std::string& sql) {
        std::lock_guard<std::mutex> lk(mu);
        if (!connect()) return false;
        return mysql_query(conn, sql.c_str()) == 0;
    }

    bool one(const std::string& sql, std::map<std::string, std::string>* out) {
        auto rows = query(sql);
        if (rows.empty()) return false;
        if (out) *out = rows[0];
        return true;
    }
};

MySQLLeadStore::MySQLLeadStore(const DbParams& p) {
    impl_ = new Impl(p);
    enabled_ = impl_->connect();
}

Lead MySQLLeadStore::save(Lead lead) {
    std::string phone = normalize_phone(lead.phone);
    if (phone.empty()) throw std::runtime_error("invalid phone number");
    lead.phone = phone;
    if (lead.lead_id.empty()) lead.lead_id = new_lead_id();
    if (lead.created_at.empty()) lead.created_at = utcnow_iso();
    std::map<std::string, std::string> existing;
    impl_->one("SELECT * FROM parkville_leads WHERE phone = " +
               impl_->q(phone) + " AND lead_type = " +
               impl_->q(lead.lead_type), &existing);
    if (!existing.empty()) {
        std::string name = lead.customer_name.empty()
            ? existing["customer_name"] : lead.customer_name;
        std::string pdate = lead.preferred_date.empty()
            ? existing["preferred_date"] : lead.preferred_date;
        std::string ptime = lead.preferred_time.empty()
            ? existing["preferred_time"] : lead.preferred_time;
        impl_->exec(
            "UPDATE parkville_leads SET customer_name = " + impl_->q(name) +
            ", customer_purpose = " + impl_->q(lead.customer_purpose) +
            ", budget = " + impl_->q(lead.budget) +
            ", property_requirement = " + impl_->q(lead.property_requirement) +
            ", preferred_date = " + impl_->q(pdate) +
            ", preferred_time = " + impl_->q(ptime) +
            ", main_interest = " + impl_->q(lead.main_interest) +
            ", objections = " + impl_->q(lead.objections) +
            ", conversation_summary = " + impl_->q(lead.conversation_summary) +
            ", consent = " + impl_->q(lead.consent) +
            ", lead_status = " + impl_->q(lead.lead_status) +
            " WHERE lead_id = " + impl_->q(existing["lead_id"]));
        lead.lead_id = existing["lead_id"];
        lead.duplicate = true;
        return lead;
    }
    json row = lead.to_row();
    std::string cols, vals;
    for (size_t i = 0; i < LEAD_COLUMN_COUNT; ++i) {
        if (i) { cols += ", "; vals += ", "; }
        cols += LEAD_COLUMNS[i];
        vals += impl_->q(row[LEAD_COLUMNS[i]].get<std::string>());
    }
    impl_->exec("INSERT INTO parkville_leads (" + cols + ") VALUES (" + vals + ")");
    return lead;
}

bool MySQLLeadStore::get(const std::string& lead_id, Lead* out) {
    std::map<std::string, std::string> row;
    if (!impl_->one("SELECT * FROM parkville_leads WHERE lead_id = " +
                    impl_->q(lead_id), &row))
        return false;
    *out = Lead::from_row(row);
    return true;
}

std::vector<Lead> MySQLLeadStore::list() {
    auto rows = impl_->query(
        "SELECT * FROM parkville_leads ORDER BY created_at, lead_id");
    std::vector<Lead> out;
    for (const auto& r : rows) out.push_back(Lead::from_row(r));
    return out;
}

int MySQLLeadStore::count() {
    std::map<std::string, std::string> row;
    if (!impl_->one("SELECT COUNT(*) AS n FROM parkville_leads", &row)) return 0;
    try { return std::stoi(row["n"]); } catch (...) { return 0; }
}
#endif  // PARKVILLE_HAS_MYSQL

// ---------------- minimal XLSX writer (stored ZIP, inline strings) ----
// Produces a valid .xlsx readable by Excel/openpyxl without zlib:
// ZIP entries use method 0 (stored). Sheet data uses inlineStr cells.

namespace {

uint32_t crc32_table[256];
bool crc_ready = false;
void crc_init() {
    if (crc_ready) return;
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k)
            c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        crc32_table[i] = c;
    }
    crc_ready = true;
}
uint32_t crc32_of(const std::string& data) {
    crc_init();
    uint32_t c = 0xFFFFFFFFu;
    for (unsigned char b : data) c = crc32_table[(c ^ b) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

void put16(std::string& out, uint16_t v) {
    out += (char)(v & 0xFF); out += (char)((v >> 8) & 0xFF);
}
void put32(std::string& out, uint32_t v) {
    out += (char)(v & 0xFF); out += (char)((v >> 8) & 0xFF);
    out += (char)((v >> 16) & 0xFF); out += (char)((v >> 24) & 0xFF);
}

std::string xml_escape(const std::string& s) {
    std::string out;
    for (char c : s) {
        switch (c) {
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            case '"': out += "&quot;"; break;
            case '\'': out += "&apos;"; break;
            default: out += c;
        }
    }
    return out;
}

std::string col_letter(int idx) {  // 1-based
    std::string s;
    while (idx > 0) {
        int r = (idx - 1) % 26;
        s = (char)('A' + r) + s;
        idx = (idx - 1) / 26;
    }
    return s;
}

struct ZipEntry { std::string name, data; };

std::string build_zip(const std::vector<ZipEntry>& entries) {
    std::string out;
    std::string central;
    uint32_t offset = 0;
    for (const auto& e : entries) {
        uint16_t name_len = (uint16_t)e.name.size();
        uint32_t crc = crc32_of(e.data);
        uint32_t size = (uint32_t)e.data.size();
        // local file header
        put32(out, 0x04034b50); put16(out, 20); put16(out, 0);
        put16(out, 0); put16(out, 0); put16(out, 0);
        put32(out, crc); put32(out, size); put32(out, size);
        put16(out, name_len); put16(out, 0);
        out += e.name; out += e.data;
        // central directory record
        put32(central, 0x02014b50); put16(central, 20); put16(central, 20);
        put16(central, 0); put16(central, 0); put16(central, 0); put16(central, 0);
        put32(central, crc); put32(central, size); put32(central, size);
        put16(central, name_len); put16(central, 0); put16(central, 0);
        put16(central, 0); put16(central, 0); put32(central, 0);
        put32(central, offset);
        central += e.name;
        offset += (uint32_t)(30 + name_len + e.data.size());
    }
    uint32_t cd_offset = offset;
    uint32_t cd_size = (uint32_t)central.size();
    out += central;
    put32(out, 0x06054b50); put16(out, 0); put16(out, 0);
    put16(out, (uint16_t)entries.size()); put16(out, (uint16_t)entries.size());
    put32(out, cd_size); put32(out, cd_offset); put16(out, 0);
    return out;
}

}  // namespace

// ---------------- LeadStore ----------------

std::unique_ptr<LeadBackend> LeadStore::default_backend() {
#ifdef PARKVILLE_HAS_MYSQL
    DbParams p = db_params_from_env();
    if (mysql_configured(p)) {
        try {
            auto s = std::make_unique<MySQLLeadStore>(p);
            if (s->enabled()) return s;
        } catch (...) {}
    }
#endif
    return std::make_unique<MemoryLeadStore>();
}

LeadStore::LeadStore(const std::string& xlsx_path_) {
    backend_ = default_backend();
    const char* env_path = getenv("PARKVILLE_LEADS_XLSX");
    xlsx_path = !xlsx_path_.empty() ? xlsx_path_
                  : (env_path && *env_path ? env_path : "parkville_leads.xlsx");
}

Lead LeadStore::save(Lead lead) {
    Lead saved = backend_->save(lead);
    try { export_xlsx(); } catch (...) {}
    return saved;
}

bool LeadStore::get(const std::string& lead_id, Lead* out) {
    return backend_->get(lead_id, out);
}

std::vector<Lead> LeadStore::list() { return backend_->list(); }
int LeadStore::count() { return backend_->count(); }

std::string LeadStore::export_xlsx(const std::string& path) {
    std::string target = path.empty() ? xlsx_path : path;
    size_t slash = target.find_last_of("/\\");
    if (slash != std::string::npos)
        ensure_dir(target.substr(0, slash));

    auto leads = list();

    // worksheet XML with inline strings
    std::string sheet =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
        "<worksheet xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\">"
        "<sheetData>";
    auto emit_row = [&](const std::vector<std::string>& cells) {
        sheet += "<row>";
        for (size_t i = 0; i < cells.size(); ++i) {
            sheet += "<c r=\"" + col_letter((int)i + 1) +
                     "\" t=\"inlineStr\"><is><t xml:space=\"preserve\">" +
                     xml_escape(cells[i]) + "</t></is></c>";
        }
        sheet += "</row>";
    };
    std::vector<std::string> header;
    for (size_t i = 0; i < LEAD_COLUMN_COUNT; ++i) header.push_back(LEAD_COLUMNS[i]);
    emit_row(header);
    for (const auto& l : leads) {
        json row = l.to_row();
        std::vector<std::string> cells;
        for (size_t i = 0; i < LEAD_COLUMN_COUNT; ++i)
            cells.push_back(row[LEAD_COLUMNS[i]].get<std::string>());
        emit_row(cells);
    }
    sheet += "</sheetData></worksheet>";

    // column widths via <cols>
    std::string cols = "<cols>";
    for (size_t i = 0; i < LEAD_COLUMN_COUNT; ++i) {
        int width = (int)strlen(LEAD_COLUMNS[i]) + 2;
        if (width > 40) width = 40;
        cols += "<col min=\"" + std::to_string(i + 1) + "\" max=\"" +
                std::to_string(i + 1) + "\" width=\"" + std::to_string(width) +
                "\" customWidth=\"1\"/>";
    }
    cols += "</cols>";
    sheet.insert(sheet.find("<sheetData>"), cols);

    const std::string content_types =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
        "<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">"
        "<Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>"
        "<Default Extension=\"xml\" ContentType=\"application/xml\"/>"
        "<Override PartName=\"/xl/workbook.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml\"/>"
        "<Override PartName=\"/xl/worksheets/sheet1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml\"/>"
        "</Types>";
    const std::string rels =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
        "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">"
        "<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument\" Target=\"xl/workbook.xml\"/>"
        "</Relationships>";
    const std::string workbook =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
        "<workbook xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\" "
        "xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\">"
        "<sheets><sheet name=\"Leads\" sheetId=\"1\" r:id=\"rId1\"/></sheets></workbook>";
    const std::string workbook_rels =
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
        "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">"
        "<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet\" Target=\"worksheets/sheet1.xml\"/>"
        "</Relationships>";

    std::string blob = build_zip({
        {"[Content_Types].xml", content_types},
        {"_rels/.rels", rels},
        {"xl/workbook.xml", workbook},
        {"xl/_rels/workbook.xml.rels", workbook_rels},
        {"xl/worksheets/sheet1.xml", sheet},
    });

    // atomic write via temp file + rename
    std::string tmp = target + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out.write(blob.data(), (std::streamsize)blob.size());
    }
    if (std::rename(tmp.c_str(), target.c_str()) != 0) {
        std::remove(tmp.c_str());
        throw std::runtime_error("failed to write xlsx: " + target);
    }
    return target;
}

json lead_summary_dict(const Lead* lead) {
    if (!lead) return json();
    std::string label = lead->lead_type;
    for (const auto& kv : LEAD_TYPE_LABELS)
        if (lead->lead_type == kv[0]) label = kv[1];
    return json{
        {"lead_id", lead->lead_id},
        {"lead_type", lead->lead_type},
        {"lead_type_label", label},
        {"customer_name", lead->customer_name},
        {"phone", lead->phone},
        {"preferred_date", lead->preferred_date},
        {"preferred_time", lead->preferred_time},
        {"lead_status", lead->lead_status},
        {"duplicate", lead->duplicate},
    };
}

json leads_to_jsonable(const std::vector<Lead>& leads) {
    json out = json::array();
    for (const auto& l : leads) {
        json row = l.to_row();
        std::string label = l.lead_type;
        for (const auto& kv : LEAD_TYPE_LABELS)
            if (l.lead_type == kv[0]) label = kv[1];
        row["lead_type_label"] = label;
        out.push_back(row);
    }
    return out;
}

}  // namespace pk
