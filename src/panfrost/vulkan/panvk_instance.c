/*
 * Copyright © 2021 Collabora Ltd.
 * Copyright © 2026 NXP
 *
 * Derived from tu_device.c which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 * Copyright © 2015 Intel Corporation
 *
 * SPDX-License-Identifier: MIT
 */

#include "util/build_id.h"
#include "panvk_drirc.h"
#include "util/mesa-blake3.h"
#include "util/os_misc.h"
#include "util/u_call_once.h"
#include "util/os_time.h"
#include "util/simple_mtx.h"
#include <inttypes.h>
#include <stdio.h>

#include "vk_alloc.h"
#include "vk_log.h"

#include "pan_trace.h"

#include "panvk_entrypoints.h"
#include "panvk_instance.h"
#include "panvk_macros.h"
#include "panvk_physical_device.h"

#ifdef HAVE_VALGRIND
#include <memcheck.h>
#include <valgrind.h>
#define VG(x) x
#else
#define VG(x)
#endif

static const struct debug_control panvk_debug_options[] = {
   {"startup", PANVK_DEBUG_STARTUP},
   {"nir", PANVK_DEBUG_NIR},
   {"trace", PANVK_DEBUG_TRACE},
   {"sync", PANVK_DEBUG_SYNC},
   {"noafbc", PANVK_DEBUG_NO_AFBC},
   {"linear", PANVK_DEBUG_LINEAR},
   {"dump", PANVK_DEBUG_DUMP},
   {"cs", PANVK_DEBUG_CS},
   {"copy_gfx", PANVK_DEBUG_COPY_GFX},
   {"force_simultaneous", PANVK_DEBUG_FORCE_SIMULTANEOUS},
   {"implicit_others_inv", PANVK_DEBUG_IMPLICIT_OTHERS_INV},
   {"force_blackhole", PANVK_DEBUG_FORCE_BLACKHOLE},
   {"wsi_no_afbc", PANVK_DEBUG_WSI_NO_AFBC},
   {"no_wb_mmap", PANVK_DEBUG_NO_WB_MMAP},
   {"no_user_mmap_sync", PANVK_DEBUG_NO_USER_MMAP_SYNC},
   {"cached_before_coherent", PANVK_DEBUG_CACHED_BEFORE_COHERENT},
   {"no_extended_va_range", PANVK_DEBUG_NO_EXTENDED_VA_RANGE},
   {"hsr_prepass", PANVK_DEBUG_HSR_PREPASS},
   {"no_crc", PANVK_DEBUG_NO_CRC},
   {"no_fb_barrier", PANVK_DEBUG_NO_FB_BARRIER},
   {"no_batch_overlap", PANVK_DEBUG_NO_BATCH_OVERLAP},
   {"fb_barrier_prim", PANVK_DEBUG_FB_BARRIER_PRIM},
   {"flush_every_job", PANVK_DEBUG_FLUSH_EVERY_JOB},
   {"no_lazy_vs_dep", PANVK_DEBUG_NO_LAZY_VS_DEP},
   {"full_bo_lists", PANVK_DEBUG_FULL_BO_LISTS},
   {"no_live_bos", PANVK_DEBUG_NO_LIVE_BOS},
   {"zs_preload_early", PANVK_DEBUG_ZS_PRELOAD_EARLY},
   {"no_rp_merge", PANVK_DEBUG_NO_RP_MERGE},
   {"no_copy_fold", PANVK_DEBUG_NO_COPY_FOLD},
   {"no_copy_merge", PANVK_DEBUG_NO_COPY_MERGE},
   {"no_xfb", PANVK_DEBUG_NO_XFB},
   {"no_pgq", PANVK_DEBUG_NO_PGQ},
   {"dxvk", PANVK_DEBUG_DXVK},
   {"no_dxvk", PANVK_DEBUG_NO_DXVK},
   {"no_fs_clip", PANVK_DEBUG_NO_FS_CLIP},
   {"no_clip_drop", PANVK_DEBUG_NO_CLIP_DROP},
   {"no_tess", PANVK_DEBUG_NO_TESS},
   {"tess", PANVK_DEBUG_TESS},
   {"vklog", PANVK_DEBUG_VKLOG},
   {NULL, 0},
};

uint64_t panvk_debug;

bool panvk_valk_stats_on;
struct panvk_valk_stats panvk_valk_stats;

/* Called after each vkQueueSubmit when VALK_STATS is set: prints the
 * counters' change since the last line, at most once per second. */
void
panvk_valk_stats_print(void)
{
   static simple_mtx_t mtx = SIMPLE_MTX_INITIALIZER;
   static struct panvk_valk_stats prev;
   static int64_t t0, last;
   int64_t now = os_time_get_nano();

   simple_mtx_lock(&mtx);
   if (!t0)
      t0 = last = now;
   if (now - last >= 1000000000ll) {
      struct panvk_valk_stats c, d;
      uint64_t *pc = (uint64_t *)&c, *pd = (uint64_t *)&d;
      const uint64_t *ps = (const uint64_t *)&panvk_valk_stats,
                     *pp = (const uint64_t *)&prev;

      for (unsigned i = 0; i < sizeof(c) / sizeof(uint64_t); i++) {
         pc[i] = __atomic_load_n(&ps[i], __ATOMIC_RELAXED);
         pd[i] = pc[i] - pp[i];
      }

      fprintf(stderr,
              "valk-stats t=%.1f dt=%.2f submits=%" PRIu64 " batches=%" PRIu64
              " vtc=%" PRIu64 " frag=%" PRIu64 " bos/batch=%.1f reissued=%" PRIu64
              " reissue_wait_ms=%.1f submit_ms=%.1f barriers=%" PRIu64
              " rp_splits=%" PRIu64 " dep_now=%" PRIu64 " dep_lazy=%" PRIu64
              " lazy_resolved=%" PRIu64 " rp_open=%" PRIu64
              " rp_merges=%" PRIu64 " rp_merge_splits=%" PRIu64
              " compute_folds=%" PRIu64 " copy_merges=%" PRIu64
              " copy_nowin=%" PRIu64 " copy_fsunk=%" PRIu64
              " draws=%" PRIu64 " late_upd=%" PRIu64 " late_kill=%" PRIu64
              " roa_zs=%" PRIu64 " roa_col=%" PRIu64 " fs_discard=%" PRIu64
              " noclip=%" PRIu64 "\n",
              (now - t0) / 1e9, (now - last) / 1e9, d.submits, d.batches,
              d.vtc_jobs, d.frag_jobs,
              d.batches ? (double)d.bos / d.batches : 0.0, d.reissued,
              d.reissue_wait_ns / 1e6, d.submit_ns / 1e6, d.barriers,
              d.barrier_rp_splits, d.dep_now, d.dep_lazy, d.dep_lazy_resolved,
              d.rp_merge_ends, d.rp_merges, d.rp_merge_splits,
              d.compute_folds, d.copy_merges,
              d.copy_merge_no_window, d.copy_merge_fs_unknown, d.draws,
              d.late_update, d.late_kill, d.roa_zs, d.roa_color, d.fs_discard,
              d.noclip);
      prev = c;
      last = now;
   }
   simple_mtx_unlock(&mtx);
}

static void
panvk_debug_init_once(void)
{
   panvk_debug =
      parse_debug_string(os_get_option("PANVK_DEBUG"), panvk_debug_options);
   /* LOCAL (Valkyrie, RP4-90): the DXVK features are on unless
    * PANVK_DEBUG=no_dxvk (see PANVK_DEBUG_DXVK in panvk_instance.h). */
   if (panvk_debug & PANVK_DEBUG_NO_DXVK)
      panvk_debug &= ~PANVK_DEBUG_DXVK;
   else
      panvk_debug |= PANVK_DEBUG_DXVK;
   panvk_valk_stats_on = os_get_option("VALK_STATS") != NULL;
}

static void
panvk_debug_init(void)
{
   static once_flag once = ONCE_FLAG_INIT;
   call_once(&once, panvk_debug_init_once);

   /* log per VkInstance creation */
   if (PANVK_DEBUG(STARTUP)) {
      char debug_string[256];
      dump_debug_control_string(debug_string, sizeof(debug_string),
                                panvk_debug_options, panvk_debug);
      mesa_logi("panvk_debug: %s", debug_string);
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
panvk_EnumerateInstanceVersion(uint32_t *pApiVersion)
{
   uint32_t version_override = vk_get_version_override();
   *pApiVersion = version_override ? version_override :
      VK_MAKE_API_VERSION(0, 1, 4, VK_HEADER_VERSION);

   return VK_SUCCESS;
}

static const struct vk_instance_extension_table panvk_instance_extensions = {
   .KHR_device_group_creation = true,
   .KHR_external_memory_capabilities = true,
   .KHR_external_semaphore_capabilities = true,
   .KHR_external_fence_capabilities = true,
   .KHR_get_physical_device_properties2 = true,
#ifdef VK_USE_PLATFORM_DISPLAY_KHR
   .KHR_get_display_properties2 = true,
#endif
#ifdef PANVK_USE_WSI_PLATFORM
   .KHR_get_surface_capabilities2 = true,
   .KHR_surface = true,
   .KHR_surface_maintenance1 = true,
   .EXT_surface_maintenance1 = true,
   .EXT_swapchain_colorspace = true,
#endif
#ifdef VK_USE_PLATFORM_DISPLAY_KHR
   .KHR_display = true,
   .EXT_acquire_drm_display = true,
   .EXT_direct_mode_display = true,
   .EXT_display_surface_counter = true,
#endif
#ifdef VK_USE_PLATFORM_WAYLAND_KHR
   .KHR_wayland_surface = true,
#endif
#ifdef VK_USE_PLATFORM_XCB_KHR
   .KHR_xcb_surface = true,
#endif
#ifdef VK_USE_PLATFORM_XLIB_KHR
   .KHR_xlib_surface = true,
#endif
#ifdef VK_USE_PLATFORM_XLIB_XRANDR_EXT
   .EXT_acquire_xlib_display = true,
#endif
   .EXT_debug_report = true,
   .EXT_debug_utils = true,
#ifndef VK_USE_PLATFORM_WIN32_KHR
   .EXT_headless_surface = true,
#endif
};

static VkResult
panvk_physical_device_try_create(struct vk_instance *vk_instance,
                                 struct _drmDevice *drm_device,
                                 struct vk_physical_device **out)
{
   struct panvk_instance *instance =
      container_of(vk_instance, struct panvk_instance, vk);

   struct panvk_physical_device *device =
      vk_zalloc(&instance->vk.alloc, sizeof(*device), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!device)
      return panvk_error(instance, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result = panvk_physical_device_init(device, instance, drm_device);
   if (result != VK_SUCCESS) {
      vk_free(&instance->vk.alloc, device);
      return result;
   }

   *out = &device->vk;
   return VK_SUCCESS;
}

static void
panvk_destroy_physical_device(struct vk_physical_device *device)
{
   panvk_physical_device_finish((struct panvk_physical_device *)device);
   vk_free(&device->instance->alloc, device);
}

static void *
panvk_kmod_zalloc(const struct pan_kmod_allocator *allocator, size_t size,
                  bool transient)
{
   const VkAllocationCallbacks *vkalloc = allocator->priv;

   void *obj = vk_zalloc(vkalloc, size, 8,
                         transient ? VK_SYSTEM_ALLOCATION_SCOPE_COMMAND
                                   : VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);

   /* We force errno to -ENOMEM on host allocation failures so we can properly
    * report it back as VK_ERROR_OUT_OF_HOST_MEMORY. */
   if (!obj)
      errno = -ENOMEM;

   return obj;
}

static void
panvk_kmod_free(const struct pan_kmod_allocator *allocator, void *data)
{
   const VkAllocationCallbacks *vkalloc = allocator->priv;

   return vk_free(vkalloc, data);
}

static void
panvk_init_dri_options(struct panvk_instance *instance)
{
   panvk_parse_dri_options(&instance->drirc,
                           &(driConfigFileParseParams) {
                              .driverName = "panvk",
                              .applicationName = instance->vk.app_info.app_name,
                              .applicationVersion = instance->vk.app_info.app_version,
                              .engineName = instance->vk.app_info.engine_name,
                              .engineVersion = instance->vk.app_info.engine_version,
                           });
}

VKAPI_ATTR VkResult VKAPI_CALL
panvk_CreateInstance(const VkInstanceCreateInfo *pCreateInfo,
                     const VkAllocationCallbacks *pAllocator,
                     VkInstance *pInstance)
{
   struct panvk_instance *instance;
   VkResult result;

   assert(pCreateInfo->sType == VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);

   panvk_debug_init();
   pan_trace_init();

   const struct build_id_note *note =
      build_id_find_nhdr_for_addr(panvk_CreateInstance);
   if (!note) {
      return panvk_errorf(NULL, VK_ERROR_INITIALIZATION_FAILED,
                          "Failed to find build-id");
   }

   unsigned build_id_len = build_id_length(note);
   if (build_id_len < BUILD_ID_EXPECTED_HASH_LENGTH) {
      return panvk_errorf(NULL, VK_ERROR_INITIALIZATION_FAILED,
                          "build-id too short.  It needs to be a SHA");
   }

   pAllocator = pAllocator ?: vk_default_allocator();
   instance = vk_zalloc(pAllocator, sizeof(*instance), 8,
                        VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!instance)
      return panvk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct vk_instance_dispatch_table dispatch_table;

   vk_instance_dispatch_table_from_entrypoints(
      &dispatch_table, &panvk_instance_entrypoints, true);
   vk_instance_dispatch_table_from_entrypoints(
      &dispatch_table, &wsi_instance_entrypoints, false);
   result = vk_instance_init(&instance->vk, &panvk_instance_extensions,
                             &dispatch_table, pCreateInfo, pAllocator);
   if (result != VK_SUCCESS) {
      vk_free(pAllocator, instance);
      return panvk_error(NULL, result);
   }

   panvk_init_dri_options(instance);

   if (PANVK_DEBUG(VKLOG))
      instance->vk.enable_debug_logging = true;

   instance->kmod.allocator = (struct pan_kmod_allocator){
      .zalloc = panvk_kmod_zalloc,
      .free = panvk_kmod_free,
      .priv = &instance->vk.alloc,
   };

   instance->vk.physical_devices.try_create_for_drm =
      panvk_physical_device_try_create;
   instance->vk.physical_devices.destroy = panvk_destroy_physical_device;

   if (PANVK_DEBUG(STARTUP))
      mesa_logi("Created an instance");

   VG(VALGRIND_CREATE_MEMPOOL(instance, 0, false));

   STATIC_ASSERT(sizeof(instance->driver_build_sha) == BLAKE3_KEY_LEN);
   copy_build_id_to_sha1(instance->driver_build_sha, note);

   *pInstance = panvk_instance_to_handle(instance);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
panvk_DestroyInstance(VkInstance _instance,
                      const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(panvk_instance, instance, _instance);

   if (!instance)
      return;

   driDestroyOptionCache(&instance->drirc.options);
   driDestroyOptionInfo(&instance->drirc.available_options);

   vk_instance_finish(&instance->vk);
   vk_free(&instance->vk.alloc, instance);
}

VKAPI_ATTR VkResult VKAPI_CALL
panvk_EnumerateInstanceLayerProperties(uint32_t *pPropertyCount,
                                       VkLayerProperties *pProperties)
{
   *pPropertyCount = 0;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
panvk_EnumerateInstanceExtensionProperties(const char *pLayerName,
                                           uint32_t *pPropertyCount,
                                           VkExtensionProperties *pProperties)
{
   if (pLayerName)
      return panvk_error(NULL, VK_ERROR_LAYER_NOT_PRESENT);

   return vk_enumerate_instance_extension_properties(
      &panvk_instance_extensions, pPropertyCount, pProperties);
}

PFN_vkVoidFunction
panvk_GetInstanceProcAddr(VkInstance _instance, const char *pName)
{
   VK_FROM_HANDLE(panvk_instance, instance, _instance);
   return vk_instance_get_proc_addr(instance ? &instance->vk : NULL,
                                    &panvk_instance_entrypoints, pName);
}

/* The loader wants us to expose a second GetInstanceProcAddr function
 * to work around certain LD_PRELOAD issues seen in apps.
 */
PUBLIC
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName)
{
   return panvk_GetInstanceProcAddr(instance, pName);
}
