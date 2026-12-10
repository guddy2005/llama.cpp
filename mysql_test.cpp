#include <iostream>
#include <cstdlib>
#include <mysql.h>

int main() {
    const char* host = getenv("DB_HOST");
    const char* user = getenv("DB_USER");
    const char* password = getenv("DB_PASSWORD");
    const char* database = getenv("DB_NAME");

    if (!host || !user || !password || !database) {
        std::cerr << "FAILED: Missing DB environment variables\n";
        return 1;
    }

    MYSQL* conn = mysql_init(nullptr);

    if (!conn) {
        std::cerr << "FAILED: mysql_init\n";
        return 1;
    }

    if (!mysql_real_connect(conn, host, user, password,
                            database, 3306, nullptr, 0)) {
        std::cerr << "FAILED: " << mysql_error(conn) << "\n";
        mysql_close(conn);
        return 1;
    }

    std::cout << "SUCCESS: MySQL connected!\n";
    std::cout << "Database: " << mysql_get_server_info(conn) << "\n";

    if (mysql_query(conn, "SELECT DATABASE()") == 0) {
        MYSQL_RES* result = mysql_store_result(conn);
        MYSQL_ROW row = mysql_fetch_row(result);

        if (row && row[0])
            std::cout << "Connected DB: " << row[0] << "\n";

        mysql_free_result(result);
    }

    mysql_close(conn);
    return 0;
}
