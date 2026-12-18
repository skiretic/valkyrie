/*
 * Copyright © 2021 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#ifndef PANVK_INSTANCE_H
#define PANVK_INSTANCE_H

#include <stdint.h>

#include "vk_instance.h"
#include "panvk_drirc.h"

#include "lib/kmod/pan_kmod.h"

#define PANVK_DEBUG(category) (unlikely(panvk_debug & PANVK_DEBUG_##category))

enum panvk_debug_flags {
   PANVK_DEBUG_STARTUP = 1 << 0,
   PANVK_DEBUG_NIR = 1 << 1,
   PANVK_DEBUG_TRACE = 1 << 2,
   PANVK_DEBUG_SYNC = 1 << 3,
   PANVK_DEBUG_NO_AFBC = 1 << 4,
   PANVK_DEBUG_LINEAR = 1 << 5,
   PANVK_DEBUG_DUMP = 1 << 6,
   PANVK_DEBUG_CS = 1 << 8,
   PANVK_DEBUG_COPY_GFX = 1 << 9,
   PANVK_DEBUG_FORCE_SIMULTANEOUS = 1 << 10,
   PANVK_DEBUG_IMPLICIT_OTHERS_INV = 1 << 11,
   PANVK_DEBUG_FORCE_BLACKHOLE = 1 << 12,
   PANVK_DEBUG_WSI_NO_AFBC = 1 << 13,
   PANVK_DEBUG_NO_WB_MMAP = 1 << 14,
   PANVK_DEBUG_NO_USER_MMAP_SYNC = 1 << 15,
   PANVK_DEBUG_CACHED_BEFORE_COHERENT = 1 << 16,
   PANVK_DEBUG_NO_EXTENDED_VA_RANGE = 1 << 17,
   PANVK_DEBUG_HSR_PREPASS = 1 << 18,
   PANVK_DEBUG_NO_CRC = 1 << 19,
   PANVK_DEBUG_NO_FB_BARRIER = 1 << 20,
   PANVK_DEBUG_NO_BATCH_OVERLAP = 1 << 21,
   PANVK_DEBUG_FB_BARRIER_PRIM = 1 << 22,
   PANVK_DEBUG_FLUSH_EVERY_JOB = 1 << 23,
   PANVK_DEBUG_NO_LAZY_VS_DEP = 1 << 24,
   PANVK_DEBUG_FULL_BO_LISTS = 1 << 25,
   PANVK_DEBUG_NO_LIVE_BOS = 1 << 26,
   PANVK_DEBUG_ZS_PRELOAD_EARLY = 1 << 27,
   PANVK_DEBUG_NO_RP_MERGE = 1 << 28,
   PANVK_DEBUG_NO_COPY_FOLD = 1 << 29,
   PANVK_DEBUG_NO_COPY_MERGE = 1 << 30,
};

/* LOCAL (Valkyrie, RP4-71): PANVK_DEBUG=no_xfb hides VK_EXT_transform_feedback
 * on v9 JM (see research/valkyrie-xfb.md). Kept out of the enum (and away from
 * its 32-bit range) so other knobs can be added there without clashing. */
#define PANVK_DEBUG_NO_XFB (1ull << 40)
/* LOCAL (Valkyrie, RP4-71): PANVK_DEBUG=no_pgq hides
 * VK_EXT_primitives_generated_query on v9 JM. */
#define PANVK_DEBUG_NO_PGQ (1ull << 41)
/* LOCAL (Valkyrie, RP4-90): PANVK_DEBUG=dxvk, opt-in DXVK compatibility on v9
 * JM (research/windows-x86-stress.md in the rp4pro repo). Advertises what
 * DXVK requires and Mali v9 lacks: shaderClipDistance (fragment-shader
 * discard), shaderCullDistance (whole-primitive test in the fragment
 * shader), robustness2 nullDescriptor + robustBufferAccess2,
 * fillModeNonSolid (polygon mode passthrough GS) and multiViewport (one
 * rasterization draw per viewport). ON by default since valkyrie-dxvk-default
 * (set in panvk_debug_init_once()); PANVK_DEBUG=no_dxvk turns it off (the
 * pre-RP4-90 feature set), PANVK_DEBUG=dxvk is accepted and changes nothing. */
#define PANVK_DEBUG_DXVK (1ull << 42)
/* LOCAL (Valkyrie, RP4-90): opt-out of the DXVK features, see above. */
#define PANVK_DEBUG_NO_DXVK (1ull << 43)
/* LOCAL (Valkyrie, RP4-90 perf): measurement knobs for the DXVK switch.
 * no_fs_clip skips the FS clip/cull tests (WRONG with live clip planes; an
 * upper bound of their cost). no_clip_drop keeps VS clip distances that are
 * the constant 0 (the A side of the drop in panvk_drop_zero_clip_stores()). */
#define PANVK_DEBUG_NO_FS_CLIP (1ull << 50)
#define PANVK_DEBUG_NO_CLIP_DROP (1ull << 51)
/* LOCAL (Valkyrie, RP4-93): tessellationShader on v9 JM (compute emulation,
 * research/valkyrie-tess.md) is OFF by default: PANVK_DEBUG=tess advertises
 * it (and the tessellation limits), which lifts DXVK from feature level 10_1
 * to 11_0. PANVK_DEBUG=no_tess hides it even with tess set. */
#define PANVK_DEBUG_NO_TESS (1ull << 52)
#define PANVK_DEBUG_TESS (1ull << 53)
/* Valkyrie: print the driver's vk_errorf()/vk_logw() messages (vk_log.c only
 * prints them in debug builds or to a debug-utils messenger) to the Mesa log,
 * stderr by default. */
#define PANVK_DEBUG_VKLOG (1ull << 54)

extern uint64_t panvk_debug;

/* LOCAL (Valkyrie, valkyrie-perf): VALK_STATS=1 prints one line of driver
 * counters per second to stderr (submits, batches, jobs, BOs listed, time in
 * vkQueueSubmit, re-issue waits, barrier splits), to see an app's submit
 * pattern without a capture. Off: one predicted branch per counted event. */
struct panvk_valk_stats {
   uint64_t submits, batches, vtc_jobs, frag_jobs, bos, reissued,
      reissue_wait_ns, submit_ns, barriers, barrier_rp_splits, dep_now,
      dep_lazy, dep_lazy_resolved, rp_merges, rp_merge_splits, rp_merge_ends,
      compute_folds, copy_merges, copy_merge_no_window, copy_merge_fs_unknown,
      /* RP4-90 perf: draws (DCDs), late ZS update, late kill, in-pass
       * barrier ROA on ZS / colour, FS discard, FS clip test skipped */
      draws, late_update, late_kill, roa_zs, roa_color, fs_discard, noclip;
};

extern bool panvk_valk_stats_on;
extern struct panvk_valk_stats panvk_valk_stats;

#define VALK_STAT_ADD(field, n)                                                \
   do {                                                                        \
      if (unlikely(panvk_valk_stats_on))                                       \
         __atomic_fetch_add(&panvk_valk_stats.field, (uint64_t)(n),            \
                            __ATOMIC_RELAXED);                                 \
   } while (0)

void panvk_valk_stats_print(void);

#if defined(VK_USE_PLATFORM_WAYLAND_KHR) || \
    defined(VK_USE_PLATFORM_XCB_KHR) || \
    defined(VK_USE_PLATFORM_XLIB_KHR) || \
    defined(VK_USE_PLATFORM_DISPLAY_KHR)
#define PANVK_USE_WSI_PLATFORM
#endif

struct panvk_instance {
   struct vk_instance vk;

   uint32_t api_version;

   struct panvk_drirc drirc;

   uint8_t driver_build_sha[BLAKE3_KEY_LEN];

   struct {
      struct pan_kmod_allocator allocator;
   } kmod;
};

VK_DEFINE_HANDLE_CASTS(panvk_instance, vk.base, VkInstance,
                       VK_OBJECT_TYPE_INSTANCE)

static inline struct panvk_instance *
to_panvk_instance(struct vk_instance *instance)
{
   return container_of(instance, struct panvk_instance, vk);
}

#endif
