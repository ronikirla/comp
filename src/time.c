#include "time.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>

static bool parse_time_part(const char *start, const char *end, double *out) {
    // Trim surrounding whitespace
    while (start < end && isspace((unsigned char)*start)) start++;
    while (end > start && isspace((unsigned char)*(end - 1))) end--;
    if (start == end) return false;

    // Only digits and at most one decimal point are allowed; at least one digit
    bool seen_digit = false;
    bool seen_dot = false;
    for (const char *p = start; p < end; p++) {
        if (isdigit((unsigned char)*p)) {
            seen_digit = true;
        } else if (*p == '.') {
            if (seen_dot) return false;
            seen_dot = true;
        } else {
            return false;
        }
    }
    if (!seen_digit) return false;

    char buf[64];
    size_t len = (size_t)(end - start);
    if (len >= sizeof(buf)) return false;
    memcpy(buf, start, len);
    buf[len] = '\0';
    *out = strtod(buf, NULL);
    return true;
}

bool duration_parse_float(const char *str, Duration *out) {
    if (!str || !out) return false;

    // Trim surrounding whitespace
    while (*str && isspace((unsigned char)*str)) str++;
    const char *end = str + strlen(str);
    while (end > str && isspace((unsigned char)*(end - 1))) end--;
    if (str == end) return false;

    // Split on ':' into 1..3 numeric parts (ss, mm:ss, or hh:mm:ss)
    double parts[3];
    int nparts = 0;
    const char *part_start = str;
    for (const char *p = str; p <= end; p++) {
        if (p == end || *p == ':') {
            if (nparts >= 3) return false;
            if (!parse_time_part(part_start, p, &parts[nparts])) return false;
            nparts++;
            part_start = p + 1;
        }
    }

    double total_seconds;
    if (nparts == 1) {
        total_seconds = parts[0];
    } else if (nparts == 2) {
        total_seconds = parts[0] * 60.0 + parts[1];
    } else {
        total_seconds = parts[0] * 3600.0 + parts[1] * 60.0 + parts[2];
    }

    out->seconds = total_seconds;
    return true;
}

bool duration_parse(const char *str, Duration *out) {
    return duration_parse_float(str, out);
}

void duration_format(const Duration *d, char *buf, int bufsize) {
    if (!d || !buf || bufsize <= 0) return;

    double abs_sec = fabs(d->seconds);
    int hours = (int)(abs_sec / 3600.0);
    int minutes = (int)((abs_sec - hours * 3600.0) / 60.0);
    double secs = abs_sec - hours * 3600.0 - minutes * 60.0;

    const char *sign = d->seconds < 0 ? "-" : "";

    if (hours > 0) {
        snprintf(buf, bufsize, "%s%d:%02d:%06.3f", sign, hours, minutes, secs);
    } else {
        snprintf(buf, bufsize, "%s%d:%06.3f", sign, minutes, secs);
    }
}

Duration duration_add(const Duration *a, const Duration *b) {
    Duration result;
    result.seconds = a->seconds + b->seconds;
    return result;
}

Duration duration_sub(const Duration *a, const Duration *b) {
    Duration result;
    result.seconds = a->seconds - b->seconds;
    return result;
}

Duration duration_mul(const Duration *a, double factor) {
    Duration result;
    result.seconds = a->seconds * factor;
    return result;
}

Duration duration_div(const Duration *a, double divisor) {
    Duration result;
    result.seconds = a->seconds / divisor;
    return result;
}

Duration duration_zero(void) {
    Duration result = {0.0};
    return result;
}

bool duration_lt(const Duration *a, const Duration *b) {
    return a->seconds < b->seconds;
}

bool duration_gt(const Duration *a, const Duration *b) {
    return a->seconds > b->seconds;
}

bool duration_eq_approx(const Duration *a, const Duration *b, double epsilon) {
    return fabs(a->seconds - b->seconds) < epsilon;
}