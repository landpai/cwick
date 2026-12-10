/* Offline probe for cwick_tools_extract: feed it raw model text and print the
 * JSON the server would hand to a client. No model, no Metal, no server.
 *
 *   toolprobe            run the built-in cases
 *   toolprobe <file>     run the whole file as one answer
 *
 * Built to answer a specific question: when an agent session emits tool calls
 * whose arguments contain mismatched quotes, is the damage already in the raw
 * text, or does the extractor introduce it? */
#include "../src/tools.h"
#include "../src/json.h"
#include "../src/util.h"

#include <stdio.h>
#include <string.h>
#include <stdlib.h>

static void show(const char *label, const char *raw) {
    cwick_error e;
    cwick_error_clear(&e);
    cwick_tool_call *calls = NULL;
    size_t n = 0;
    char *visible = NULL;
    int rc = cwick_tools_extract(raw, &calls, &n, &visible, &e);
    printf("---- %s\n", label);
    printf("raw  : [%s]\n", raw);
    printf("rc=%d calls=%zu", rc, n);
    if (rc != 0) printf(" err=%s", cwick_error_message(&e));
    printf("\n");
    for (size_t i = 0; i < n; i++)
        printf("call%zu: %s %s\n", i, calls[i].name,
               calls[i].arguments_json ? calls[i].arguments_json : "(null)");
    if (visible && *visible) printf("visible: [%s]\n", visible);
    free(visible);
    cwick_tool_calls_free(calls, n);
}

int main(int argc, char **argv) {
    if (argc > 1) {
        FILE *f = fopen(argv[1], "rb");
        if (!f) { perror(argv[1]); return 2; }
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        char *buf = cwick_xmalloc((size_t)sz + 1);
        if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); return 2; }
        buf[sz] = '\0';
        fclose(f);
        show(argv[1], buf);
        free(buf);
        return 0;
    }

    /* 1. A clean call whose value ENDS with a double quote: the case that
     *    produces `\""` in JSON and is the first suspect for a boundary bug. */
    show("clean, value ends with a quote",
         "<tool_call>\n<function=Bash>\n<parameter=command>\n"
         "node -e \"console.log('ok')\"\n</parameter>\n"
         "<parameter=description>\nrun node\n</parameter>\n"
         "</function>\n</tool_call>");

    /* 2. The same value with shell redirection, which carries `>` bytes. */
    show("clean, value carries > and ||",
         "<tool_call>\n<function=Bash>\n<parameter=command>\n"
         "ls -la /Users/wjx/Desktop/project/wjx/wjx-game/ 2>/dev/null || echo MISSING\n"
         "</parameter>\n</function>\n</tool_call>");

    /* 3. The exact tail cwick logged for req 20, byte for byte. */
    show("logged req 20 tail",
         "</think><tool_call>\n<function=Bash>\n<parameter=command>\n"
         "node -e \"const s=require('fs.readFileSync('/Users/wj/Desktop/project/wj/wj-game/pelican-biking.html,'utf8); console.log('size:\", s.length); console.log(s.slice(-200);\n"
         "</parameter>\n<parameter=description>\nCheck file tail and size.<tool_call>>\n");

    /* 4. A value that contains the literal closing tag text is not our case,
     *    but a value holding `</parameter>` mid-string shows the fail mode. */
    show("value with an inner </parameter>",
         "<tool_call>\n<function=Bash>\n<parameter=command>\n"
         "echo \"a</parameter>b\"\n</parameter>\n</function>\n</tool_call>");
    return 0;
}
