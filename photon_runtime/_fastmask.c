/*
 * _fastmask.c — Exact, single-pass C implementation of LogLLM header stripping,
 * regex masking, and 64-bit FNV-1a template hashing.
 *
 * Designed to match LogLLM customDataset.py replace_patterns() character-for-character
 * while running in ~0.05-0.15 ms per 100-line window on a single CPU core.
 */

#include <stdint.h>
#include <sys/types.h>  /* ssize_t (not pulled in by glibc's string.h) */
#include <stddef.h>
#include <string.h>

static inline int is_ascii_digit(unsigned char c) {
    return c >= '0' && c <= '9';
}

static inline int is_ascii_alpha(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

static inline int is_ascii_alnum(unsigned char c) {
    return is_ascii_alpha(c) || is_ascii_digit(c);
}

static inline int is_ascii_hex(unsigned char c) {
    return is_ascii_digit(c) || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

static inline int is_word_char(unsigned char c) {
    return is_ascii_alnum(c) || c == '_';
}

static inline int is_space_char(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

static inline int is_alnum_dot_colon_dash_us(unsigned char c) {
    return is_ascii_alnum(c) || c == '.' || c == ':' || c == '-' || c == '_';
}

static inline int is_path_body_char(unsigned char c) {
    return c != '/' && c != '\\' && !is_space_char(c) && c != '[' && c != ']';
}

static inline int wb_before(const unsigned char *s, size_t i) {
    return i == 0 || !is_word_char(s[i - 1]);
}

static inline int wb_after(const unsigned char *s, size_t end, size_t n) {
    return end == n || !is_word_char(s[end]);
}

typedef struct { const char *str; size_t len; } WordEntry;

static const WordEntry NUM_WORDS[] = {
    {"zero", 4}, {"one", 3}, {"two", 3}, {"three", 5}, {"four", 4}, {"five", 4},
    {"six", 3}, {"seven", 5}, {"eight", 5}, {"nine", 4}, {"ten", 3}, {"eleven", 6},
    {"twelve", 6}, {"thirteen", 8}, {"fourteen", 8}, {"fifteen", 7}, {"sixteen", 7},
    {"seventeen", 9}, {"eighteen", 8}, {"nineteen", 8}, {"twenty", 6}, {"thirty", 6},
    {"forty", 5}, {"fifty", 5}, {"sixty", 5}, {"seventy", 7}, {"eighty", 6},
    {"ninety", 6}, {"hundred", 7}, {"thousand", 8}, {"million", 7}, {"billion", 7}
};
static const size_t NUM_WORDS_LEN = sizeof(NUM_WORDS) / sizeof(NUM_WORDS[0]);

static const WordEntry DAY_WORDS[] = {
    {"Monday", 6}, {"Mon", 3}, {"Tuesday", 7}, {"Tue", 3}, {"Wednesday", 9}, {"Wed", 3},
    {"Thursday", 8}, {"Thu", 3}, {"Friday", 6}, {"Fri", 3}, {"Saturday", 8}, {"Sat", 3},
    {"Sunday", 6}, {"Sun", 3}
};
static const size_t DAY_WORDS_LEN = sizeof(DAY_WORDS) / sizeof(DAY_WORDS[0]);

static const WordEntry MONTH_WORDS[] = {
    {"January", 7}, {"Jan", 3}, {"February", 8}, {"Feb", 3}, {"March", 5}, {"Mar", 3},
    {"April", 5}, {"Apr", 3}, {"May", 3}, {"June", 4}, {"Jun", 3}, {"July", 4},
    {"Jul", 3}, {"August", 6}, {"Aug", 3}, {"September", 9}, {"Sep", 3},
    {"October", 7}, {"Oct", 3}, {"November", 8}, {"Nov", 3}, {"December", 8}, {"Dec", 3}
};
static const size_t MONTH_WORDS_LEN = sizeof(MONTH_WORDS) / sizeof(MONTH_WORDS[0]);

static inline size_t match_word_list(
    const unsigned char *s, size_t i, size_t n,
    const WordEntry *words, size_t n_words
) {
    if (!wb_before(s, i)) return 0;
    unsigned char c = s[i];
    for (size_t w = 0; w < n_words; w++) {
        if ((unsigned char)words[w].str[0] != c) continue;
        size_t len = words[w].len;
        if (i + len <= n && memcmp(s + i, words[w].str, len) == 0 && wb_after(s, i + len, n)) {
            return i + len;
        }
    }
    return 0;
}

/* Branch 6: \b(Month)\s+(\d{1,2})\s+\b */
static inline size_t match_month_day(const unsigned char *s, size_t i, size_t n) {
    if (!wb_before(s, i)) return 0;
    unsigned char c = s[i];
    for (size_t w = 0; w < MONTH_WORDS_LEN; w++) {
        if ((unsigned char)MONTH_WORDS[w].str[0] != c) continue;
        size_t len = MONTH_WORDS[w].len;
        if (i + len < n && memcmp(s + i, MONTH_WORDS[w].str, len) == 0) {
            size_t p = i + len;
            if (!is_space_char(s[p])) continue;
            while (p < n && is_space_char(s[p])) p++;
            size_t dstart = p;
            while (p < n && is_ascii_digit(s[p]) && (p - dstart) < 2) p++;
            if (p == dstart) continue;
            if (p >= n || !is_space_char(s[p])) continue;
            while (p < n && is_space_char(s[p])) p++;
            /* Trailing \b after \s+ requires next char to be a word char */
            if (p < n && is_word_char(s[p])) {
                return p;
            }
        }
    }
    return 0;
}

/* Branch 7: \d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(:\d{1,5})? */
static inline size_t match_ip(const unsigned char *s, size_t i, size_t n) {
    size_t p = i;
    for (int oct = 0; oct < 4; oct++) {
        if (oct > 0) {
            if (p >= n || s[p] != '.') return 0;
            p++;
        }
        size_t d = 0;
        while (p < n && is_ascii_digit(s[p]) && d < 3) {
            p++;
            d++;
        }
        if (d == 0) return 0;
    }
    if (p + 1 < n && s[p] == ':' && is_ascii_digit(s[p + 1])) {
        p++;
        size_t d = 0;
        while (p < n && is_ascii_digit(s[p]) && d < 5) {
            p++;
            d++;
        }
    }
    return p;
}

/* Branch 8 & 9: ([0-9A-Fa-f]{2}:){k}[0-9A-Fa-f]{2} */
static inline size_t match_mac(const unsigned char *s, size_t i, size_t n, int pairs_before_last) {
    size_t need = (size_t)pairs_before_last * 3 + 2;
    if (i + need > n) return 0;
    size_t p = i;
    for (int k = 0; k < pairs_before_last; k++) {
        if (!is_ascii_hex(s[p]) || !is_ascii_hex(s[p + 1]) || s[p + 2] != ':') return 0;
        p += 3;
    }
    if (!is_ascii_hex(s[p]) || !is_ascii_hex(s[p + 1])) return 0;
    return p + 2;
}

/* Branch 10: [a-zA-Z0-9]*[:\.]*([/\\]+[^/\\\s\[\]]+)+[/\\]* */
static inline size_t match_filepath(const unsigned char *s, size_t i, size_t n) {
    size_t p = i;
    while (p < n && is_ascii_alnum(s[p])) p++;
    while (p < n && (s[p] == ':' || s[p] == '.')) p++;
    if (p >= n || (s[p] != '/' && s[p] != '\\')) return 0;
    size_t segs = 0;
    while (p < n && (s[p] == '/' || s[p] == '\\')) {
        size_t slash_start = p;
        while (p < n && (s[p] == '/' || s[p] == '\\')) p++;
        size_t body_start = p;
        while (p < n && is_path_body_char(s[p])) p++;
        if (p == body_start) {
            /* Trailing slashes only valid if we already matched >= 1 segment */
            if (segs == 0) return 0;
            return p;
        }
        segs++;
        (void)slash_start;
    }
    if (segs == 0) return 0;
    while (p < n && (s[p] == '/' || s[p] == '\\')) p++;
    return p;
}

/* Branch 11 & 12: \b[0-9a-fA-F]{8}\b and \b[0-9a-fA-F]{10}\b */
static inline size_t match_hex_len(const unsigned char *s, size_t i, size_t n, size_t exact_len) {
    if (!wb_before(s, i)) return 0;
    if (i + exact_len > n) return 0;
    for (size_t k = 0; k < exact_len; k++) {
        if (!is_ascii_hex(s[i + k])) return 0;
    }
    if (!wb_after(s, i + exact_len, n)) return 0;
    return i + exact_len;
}

/* Branch 13 & 14: (\w+[\w\.]*)@(\w+[\w\.]*)(-(\w+[\w\.]*))? */
static inline size_t match_email(const unsigned char *s, size_t i, size_t n) {
    if (!is_word_char(s[i])) return 0;
    size_t p = i + 1;
    while (p < n && (is_word_char(s[p]) || s[p] == '.')) p++;
    if (p >= n || s[p] != '@') return 0;
    p++;
    if (p >= n || !is_word_char(s[p])) return 0;
    p++;
    while (p < n && (is_word_char(s[p]) || s[p] == '.')) p++;
    /* Branch 13 tries -(\w+[\w\.]*) first; note in Python regex, the middle (\w+[\w\.]*)
       has no '-' inside it, so checking s[p] == '-' directly is exact! */
    if (p + 1 < n && s[p] == '-' && is_word_char(s[p + 1])) {
        p += 2;
        while (p < n && (is_word_char(s[p]) || s[p] == '.')) p++;
    }
    return p;
}

/* Branch 15: [a-zA-Z\.\:\-\_]*\d[a-zA-Z0-9\.\:\-\_]* */
static inline size_t match_word_with_digit(const unsigned char *s, size_t i, size_t n) {
    if (!is_alnum_dot_colon_dash_us(s[i])) return 0;
    size_t p = i;
    int has_digit = 0;
    while (p < n && is_alnum_dot_colon_dash_us(s[p])) {
        if (is_ascii_digit(s[p])) has_digit = 1;
        p++;
    }
    return has_digit ? p : 0;
}

/* Try all 16 LogLLM patterns in exact precedence order at position i. */
static inline size_t match_any_at(const unsigned char *s, size_t i, size_t n) {
    unsigned char c = s[i];
    size_t end;

    /* 0..3: True / true / False / false */
    if (c == 'T' && i + 4 <= n && memcmp(s + i, "True", 4) == 0) return i + 4;
    if (c == 't' && i + 4 <= n && memcmp(s + i, "true", 4) == 0) return i + 4;
    if (c == 'F' && i + 5 <= n && memcmp(s + i, "False", 5) == 0) return i + 5;
    if (c == 'f' && i + 5 <= n && memcmp(s + i, "false", 5) == 0) return i + 5;

    /* 4: number words (all lowercase) */
    if (c >= 'a' && c <= 'z') {
        end = match_word_list(s, i, n, NUM_WORDS, NUM_WORDS_LEN);
        if (end) return end;
    }

    /* 5 & 6: weekdays and Month + day (all start uppercase) */
    if (c >= 'A' && c <= 'Z') {
        end = match_word_list(s, i, n, DAY_WORDS, DAY_WORDS_LEN);
        if (end) return end;
        end = match_month_day(s, i, n);
        if (end) return end;
    }

    /* 7: IP */
    if (is_ascii_digit(c)) {
        end = match_ip(s, i, n);
        if (end) return end;
    }

    /* 8 & 9: Special MAC (12 pairs) and MAC (6 pairs) */
    if (is_ascii_hex(c)) {
        end = match_mac(s, i, n, 11);
        if (end) return end;
        end = match_mac(s, i, n, 5);
        if (end) return end;
    }

    /* 10: File Path */
    if (is_ascii_alnum(c) || c == ':' || c == '.' || c == '/' || c == '\\') {
        end = match_filepath(s, i, n);
        if (end) return end;
    }

    /* 11 & 12: 8-hex and 10-hex */
    if (is_ascii_hex(c)) {
        end = match_hex_len(s, i, n, 8);
        if (end) return end;
        end = match_hex_len(s, i, n, 10);
        if (end) return end;
    }

    /* 13 & 14: email-dash and email */
    if (is_word_char(c)) {
        end = match_email(s, i, n);
        if (end) return end;
    }

    /* 15: word containing digit */
    if (is_alnum_dot_colon_dash_us(c)) {
        end = match_word_with_digit(s, i, n);
        if (end) return end;
    }

    return 0;
}

/* Check if matched span [i, end) represents an explicit zero value (e.g. "0", "00000000", "0x0", "0.0"). */
static inline int is_zero_token(const unsigned char *s, size_t i, size_t end) {
    size_t len = end - i;
    if (len == 0) return 0;
    /* "zero" word */
    if (len == 4 && memcmp(s + i, "zero", 4) == 0) return 1;
    /* Optional 0x / 0X prefix */
    size_t p = i;
    if (len >= 3 && s[p] == '0' && (s[p + 1] == 'x' || s[p + 1] == 'X')) {
        p += 2;
    }
    int saw_zero = 0;
    while (p < end) {
        unsigned char c = s[p++];
        if (c == '0') {
            saw_zero = 1;
        } else if (c == '.' && p < end) {
            continue;
        } else {
            return 0;
        }
    }
    return saw_zero;
}

/* Mask one content slice [src, src+slen) into dst (capacity dcap). Returns output length or -1 on overflow. */
static ssize_t mask_one_content(
    const unsigned char *src, size_t slen,
    unsigned char *dst, size_t dcap,
    int preserve_zero,
    uint64_t *out_hash
) {
    /* Pass 1: replace [\.] {3,} with ".. " into a stack buffer (or heap-free chunk if short). */
    unsigned char stack_buf[4096];
    unsigned char *tmp = stack_buf;
    size_t tlen = 0;

    /* Fast check: does src contain "..." at all? */
    int has_triple_dot = 0;
    if (slen >= 3) {
        for (size_t i = 0; i + 2 < slen; i++) {
            if (src[i] == '.' && src[i + 1] == '.' && src[i + 2] == '.') {
                has_triple_dot = 1;
                break;
            }
        }
    }

    const unsigned char *work;
    size_t wlen;
    if (!has_triple_dot) {
        work = src;
        wlen = slen;
    } else {
        if (slen > sizeof(stack_buf)) {
            return -2;
        }
        size_t i = 0;
        while (i < slen) {
            if (src[i] == '.' && i + 2 < slen && src[i + 1] == '.' && src[i + 2] == '.') {
                while (i < slen && src[i] == '.') i++;
                tmp[tlen++] = '.';
                tmp[tlen++] = '.';
                tmp[tlen++] = ' ';
            } else {
                tmp[tlen++] = src[i++];
            }
        }
        work = tmp;
        wlen = tlen;
    }

    /* Pass 2: left-to-right LogLLM replacement + streaming FNV-1a 64-bit hash */
    uint64_t h = 14695981039346656037ULL;
    size_t out_len = 0;
    size_t i = 0;
    while (i < wlen) {
        size_t end = match_any_at(work, i, wlen);
        if (end > i) {
            if (out_len + 3 > dcap) return -1;
            unsigned char mid = (preserve_zero && is_zero_token(work, i, end)) ? '0' : '*';
            dst[out_len++] = '<';
            dst[out_len++] = mid;
            dst[out_len++] = '>';
            h ^= (uint64_t)'<'; h *= 1099511628211ULL;
            h ^= (uint64_t)mid; h *= 1099511628211ULL;
            h ^= (uint64_t)'>'; h *= 1099511628211ULL;
            i = end;
        } else {
            if (out_len + 1 > dcap) return -1;
            unsigned char ch = work[i++];
            dst[out_len++] = ch;
            h ^= (uint64_t)ch;
            h *= 1099511628211ULL;
        }
    }
    *out_hash = h;
    return (ssize_t)out_len;
}

/*
 * Batch-process newline-delimited raw lines (or pre-stripped content lines if n_headers == 0).
 * preserve_zero != 0 masks literal zeros (0, 0x0, 00000000, zero) to <0> instead of <*>.
 */
ssize_t mask_logllm_batch_ex(
    const char *input,
    size_t input_len,
    int n_headers,
    int preserve_zero,
    char *out_buf,
    size_t out_cap,
    uint8_t *labels,
    uint64_t *hashes,
    uint32_t *offsets,
    size_t max_lines
) {
    const unsigned char *in = (const unsigned char *)input;
    unsigned char *out = (unsigned char *)out_buf;
    size_t pos = 0;
    size_t line_idx = 0;
    size_t out_pos = 0;
    offsets[0] = 0;

    while (pos < input_len && line_idx < max_lines) {
        size_t line_start = pos;
        while (pos < input_len && in[pos] != '\n') pos++;
        size_t line_end = pos;
        if (pos < input_len && in[pos] == '\n') pos++;

        size_t s = line_start;
        size_t e = line_end;
        while (s < e && is_space_char(in[s])) s++;
        while (e > s && is_space_char(in[e - 1])) e--;

        uint8_t label = 0;
        const unsigned char *content = in + s;
        size_t clen = e - s;

        if (n_headers > 0 && clen > 0) {
            size_t p = s;
            size_t tok0_start = p;
            while (p < e && !is_space_char(in[p])) p++;
            size_t tok0_len = p - tok0_start;
            label = (tok0_len == 1 && in[tok0_start] == '-') ? 0 : 1;

            int skipped = 1;
            while (skipped < n_headers && p < e) {
                while (p < e && is_space_char(in[p])) p++;
                if (p >= e) break;
                while (p < e && !is_space_char(in[p])) p++;
                skipped++;
            }
            while (p < e && is_space_char(in[p])) p++;
            if (skipped == n_headers && p < e) {
                content = in + p;
                clen = e - p;
            } else {
                content = in + e;
                clen = 0;
            }
        }

        uint64_t h = 0;
        ssize_t written = mask_one_content(
            content, clen, out + out_pos, out_cap - out_pos, preserve_zero, &h
        );
        if (written < 0) return written;

        labels[line_idx] = label;
        hashes[line_idx] = h;
        out_pos += (size_t)written;
        line_idx++;
        offsets[line_idx] = (uint32_t)out_pos;
    }
    return (ssize_t)line_idx;
}

ssize_t mask_logllm_batch(
    const char *input,
    size_t input_len,
    int n_headers,
    char *out_buf,
    size_t out_cap,
    uint8_t *labels,
    uint64_t *hashes,
    uint32_t *offsets,
    size_t max_lines
) {
    return mask_logllm_batch_ex(
        input, input_len, n_headers, 0, out_buf, out_cap, labels, hashes, offsets, max_lines
    );
}
