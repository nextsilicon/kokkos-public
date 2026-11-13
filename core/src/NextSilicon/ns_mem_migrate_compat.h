#ifndef NS_MEM_MIGRATE_COMPAT_H
#define NS_MEM_MIGRATE_COMPAT_H

#include <stdbool.h>
#include <stddef.h>

#include <nextapi/memory.h>

/*
 * Migrates [start, start + size) to runtime-selected HBM at dcode 1, or to host.
 * A true pin keeps the range at the destination; false allows automatic migration.
 */
static inline int ns_mem_migrate_compat(void *start, size_t size,
                                      enum nextapi_page_location destination, bool pin)
{
    const struct device_location_request location = {
        .location = {.scratchpad = false, .chip = 0, .die = 0, .quad = 0,
                     .row = 0, .col = 0, .dcode = 1},
        .rpt_location = RPT_DONTCARE,
        .lp = RLP_DIE,
        .rpt_dcode = RPT_DIRECTIVE,
    };
    return nextapi_mem_migrate_ex(start, size, destination, pin, location);
}

#endif /* NS_MEM_MIGRATE_COMPAT_H */
