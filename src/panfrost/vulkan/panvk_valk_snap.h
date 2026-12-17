/*
 * LOCAL (Valkyrie, RP4-96 debug): allocation event log and memory forensics
 * for PANVK_DEBUG=sync. Nothing here runs unless PANVK_DEBUG=sync is set.
 * SPDX-License-Identifier: MIT
 */
#ifndef PANVK_VALK_SNAP_H
#define PANVK_VALK_SNAP_H

#include <stddef.h>
#include <stdint.h>

#include "panvk_instance.h"

struct pandecode_context;

enum valk_ev_type {
   VEV_BO_NEW = 1, /* priv BO created: va, size, label */
   VEV_BO_FREE,    /* priv BO destroyed */
   VEV_MEM_NEW,    /* VkDeviceMemory bound: va, size */
   VEV_MEM_FREE,   /* VkDeviceMemory freed */
   VEV_BACKING,    /* pool took a BO: aux 0 = new, 1 = free list, 2 = big free list */
   VEV_RETURN,     /* pool reset gave a BO back (aux 1 = to a free list, 0 = unref) */
   VEV_ALLOC,      /* pool sub-allocation: va, size */
   VEV_SUBMIT,     /* chain submitted: va = jc, pool = cmdbuf desc pool, aux 0 vtc / 1 frag */
};

void valk_ev_log_(unsigned type, uint64_t va, uint64_t size, const void *pool,
                  unsigned aux, const char *label);

#define valk_ev_log(type, va, size, pool, aux, label)                          \
   do {                                                                        \
      if (PANVK_DEBUG(SYNC))                                                   \
         valk_ev_log_(type, va, size, pool, aux, label);                       \
   } while (0)

/* Print every logged event overlapping [va, va + len), newest first, and for
 * each sub-allocation whether its pool still owns the BO (LIVE) or gave it
 * back since. */
void valk_ev_report(uint64_t va, uint64_t len);

/* Caller holds ctx->lock. Lookup without pandecode's read-only mprotect. */
const void *valk_snap_lookup(struct pandecode_context *ctx, uint64_t va,
                             uint64_t *map_va, size_t *map_len);

/* Caller holds ctx->lock. Search every host-mapped GPU mapping for pat;
 * print up to max matches other than at skip_va. */
void valk_snap_search(struct pandecode_context *ctx, const void *pat,
                      size_t len, uint64_t skip_va, unsigned max);

/* Caller holds ctx->lock. Print every other mapped 4 KiB page whose bytes
 * equal the page at page_va (a page alias shows as an identical page). */
void valk_snap_page_alias(struct pandecode_context *ctx, uint64_t page_va);

/* Before a VK_MEMORY_MAP_PLACED_BIT_EXT mmap(MAP_FIXED): print every existing
 * mapping in [host, host + size) from /proc/self/maps, flagging DRM BO
 * mappings, which MAP_FIXED would silently replace. */
void valk_placed_check(const void *host, uint64_t size, uint64_t dev_va);

/* Note a driver BO CPU mapping; those below 4 GiB sit in the range WoW64 Wine
 * manages itself and are logged (first 64, then a count every 256). */
void valk_host_map_note(const void *host, uint64_t size, uint64_t dev_va,
                        const char *label);

void valk_host_map_drop(const void *host);

/* Check every live driver BO CPU mapping is still a /dev/dri mapping. */
unsigned valk_mapcheck(const char *why);

void valk_snap_hexdump(const char *tag, uint64_t va, const void *p, size_t len);

#endif
