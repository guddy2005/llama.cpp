#pragma once

#include "models.h"

#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

namespace pk {

// Ported from parkville/agent/lead_capture.py
// Timezone: Python used zoneinfo; we implement the Asia/Kolkata offset
// (+05:30, no DST) directly. Other tz names fall back to IST.

struct LocalDate {
    int year = 1970, month = 1, day = 1;
    int weekday() const;  // Monday=0, like Python date.weekday()
};

LocalDate today_ist();
LocalDate add_days(const LocalDate& d, int n);
std::string iso_date(const LocalDate& d);
bool valid_date(int y, int m, int d);

struct SiteVisitState {
    bool visit_requested = false;
    std::string preferred_visit_date;
    std::string preferred_visit_date_text;
    std::string preferred_visit_time;
    std::string preferred_time_period;
    std::string customer_contact;
    std::vector<std::string> missing_required_fields;
    std::string request_status = "idle";
    std::string confirmation_status = "unconfirmed";
    bool slot_confirmed = false;

    nlohmann::json to_dict() const;
    static SiteVisitState from_dict(const nlohmann::json& data);
};

std::string mask_phone(const std::string& phone);

// Extracts lead fields found in one customer message. Returns a JSON
// object containing only the keys actually found (never invents values).
nlohmann::json extract_contact_details(
    const std::string& text, const LocalDate* now = nullptr);

// Resolve English/Hindi/Hinglish date phrase to ISO YYYY-MM-DD, or "".
std::string resolve_relative_date(const std::string& expr,
                                  const LocalDate* now = nullptr);

// {"time","period","raw"} when a time expression is found, else {}.
nlohmann::json parse_time_expression(const std::string& text);

bool is_confirmation(const std::string& text);
bool is_slot_confirmation(const std::string& text);
bool is_slot_correction_no(const std::string& text);

std::vector<std::string> missing_lead_fields(const SessionState& state);

// Merge extracted details into state.entities["visit_state"].
// details: JSON object (may be empty). now: optional reference date.
SiteVisitState sync_visit_state(
    SessionState& state, const nlohmann::json& details = nlohmann::json::object(),
    std::optional<bool> visit_requested = std::nullopt,
    const LocalDate* now = nullptr);

}  // namespace pk
