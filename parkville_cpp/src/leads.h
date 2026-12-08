#pragma once

#include "models.h"
#include "repository.h"

#include <memory>
#include <string>
#include <vector>

namespace pk {

// Ported from parkville/leads.py - lead capture persistence.
// MySQL backend uses parkville_leads table; MemoryLeadStore is the
// fallback. export_xlsx() rebuilds parkville_leads.xlsx atomically.

extern const char* const LEAD_COLUMNS[];
extern const size_t LEAD_COLUMN_COUNT;

extern const char* const LEAD_TYPE_LABELS[][2];  // {key, label} pairs

struct Lead {
    std::string lead_id;
    std::string customer_name;
    std::string phone;
    std::string lead_type = "site_visit";
    std::string customer_purpose;
    std::string budget;
    std::string property_requirement;
    std::string preferred_date;
    std::string preferred_time;
    std::string main_interest;
    std::string objections;
    std::string conversation_summary;
    std::string consent = "yes";
    std::string lead_status = "pending_confirmation";
    std::string session_id;
    std::string timezone = "Asia/Kolkata";
    std::string booking_status = "pending_confirmation";
    std::string created_at;
    bool duplicate = false;

    json to_row() const;
    static Lead from_row(const std::map<std::string, std::string>& row);
};

// Returns canonical 10-digit mobile or "" if invalid.
std::string normalize_phone(const std::string& text);
std::string new_lead_id();

class LeadBackend {
public:
    virtual ~LeadBackend() = default;
    virtual Lead save(Lead lead) = 0;   // may set duplicate=true
    virtual bool get(const std::string& lead_id, Lead* out) = 0;
    virtual std::vector<Lead> list() = 0;
    virtual int count() = 0;
    virtual bool enabled() const { return true; }
};

class MemoryLeadStore : public LeadBackend {
public:
    Lead save(Lead lead) override;
    bool get(const std::string& lead_id, Lead* out) override;
    std::vector<Lead> list() override;
    int count() override { return (int)leads_.size(); }
private:
    std::map<std::string, Lead> leads_;
    std::mutex mu_;
};

#ifdef PARKVILLE_HAS_MYSQL
class MySQLLeadStore : public LeadBackend {
public:
    MySQLLeadStore(const DbParams& p);
    bool enabled() const override { return enabled_; }
    Lead save(Lead lead) override;
    bool get(const std::string& lead_id, Lead* out) override;
    std::vector<Lead> list() override;
    int count() override;
private:
    struct Impl;
    Impl* impl_;
    bool enabled_ = false;
};
#endif

// Facade: picks MySQL when configured, else in-memory. Owns the
// Excel export so every backend produces the same workbook layout.
class LeadStore {
public:
    explicit LeadStore(const std::string& xlsx_path = "");
    Lead save(Lead lead);
    bool get(const std::string& lead_id, Lead* out);
    std::vector<Lead> list();
    int count();
    std::string export_xlsx(const std::string& path = "");
    LeadBackend* backend() { return backend_.get(); }

    std::string xlsx_path;
private:
    std::unique_ptr<LeadBackend> backend_;
    static std::unique_ptr<LeadBackend> default_backend();
};

json lead_summary_dict(const Lead* lead);
json leads_to_jsonable(const std::vector<Lead>& leads);

}  // namespace pk
