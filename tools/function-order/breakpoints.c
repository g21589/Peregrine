// Records which functions of a library run, with a breakpoint at the start of each. A breakpoint
// goes away when it is hit, so that only the first call takes longer. For Linux on x86-64.
#define _GNU_SOURCE
#include <signal.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <ucontext.h>

#define BREAKPOINT 0xCC

static uint8_t *base, *first_bytes, *was_hit;
static uint64_t *functions, num_functions;

static void on_breakpoint(int signal_number, siginfo_t *info, void *context) {
    greg_t *registers = ((ucontext_t *)context)->uc_mcontext.gregs;
    uint64_t address = registers[REG_RIP] - 1 - (uint64_t)base;
    uint64_t low = 0, high = num_functions;
    while (low < high) {
        uint64_t middle = (low + high) / 2;
        if (functions[middle] < address)
            low = middle + 1;
        else
            high = middle;
    }
    if (low == num_functions || functions[low] != address) {
        signal(SIGTRAP, SIG_DFL); // Not one of these breakpoints.
        return;
    }
    was_hit[low] = 1;
    __atomic_store_n(base + address, first_bytes[low], __ATOMIC_SEQ_CST);
    registers[REG_RIP]--;
}

// Prepares the library at `library`, whose code is from `code_start` to `code_end`, given the sorted
// offsets of its functions. Returns an array that says for each function if it has run, or null.
uint8_t *prepare(uint64_t library, uint64_t *offsets, uint64_t count, uint64_t code_start,
                 uint64_t code_end) {
    base = (uint8_t *)library;
    functions = offsets;
    num_functions = count;
    first_bytes = malloc(count);
    was_hit = calloc(count, 1);
    int protection = PROT_READ | PROT_WRITE | PROT_EXEC;
    if (!first_bytes || !was_hit || mprotect(base + code_start, code_end - code_start, protection))
        return NULL;
    struct sigaction action;
    memset(&action, 0, sizeof action);
    action.sa_sigaction = on_breakpoint;
    action.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_NODEFER;
    sigaction(SIGTRAP, &action, NULL);
    for (uint64_t i = 0; i < count; i++)
        first_bytes[i] = base[offsets[i]];
    return was_hit;
}

void start(void) {
    memset(was_hit, 0, num_functions);
    for (uint64_t i = 0; i < num_functions; i++)
        base[functions[i]] = BREAKPOINT;
}

void stop(void) {
    for (uint64_t i = 0; i < num_functions; i++)
        base[functions[i]] = first_bytes[i];
}
