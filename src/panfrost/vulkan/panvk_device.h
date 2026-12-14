/*
 * Copyright © 2021 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#ifndef PANVK_DEVICE_H
#define PANVK_DEVICE_H

#include <stdint.h>

#include "vk_debug_utils.h"
#include "vk_device.h"
#include "vk_meta.h"

#include "panvk_blend.h"
#include "panvk_instance.h"
#include "panvk_macros.h"
#include "panvk_mempool.h"
#include "panvk_physical_device.h"
#include "panvk_utrace_perfetto.h"

#include "kmod/pan_kmod.h"
#include "util/perf/u_trace.h"

#include "util/hash_table.h"
#include "util/simple_mtx.h"
#include "util/u_call_once.h"
#include "util/u_dynarray.h"
#include "util/u_printf.h"
#include "util/vma.h"

/* 128 MiB */
#define PANVK_POLY_HEAP_SIZE (1 << 27)

struct panvk_precomp_cache;
struct panvk_device_draw_context;

enum panvk_queue_family {
   PANVK_QUEUE_FAMILY_GPU,
   PANVK_QUEUE_FAMILY_BIND,
   PANVK_QUEUE_FAMILY_COUNT,
};

enum panvk_va_heap_id {
   PANVK_INVALID_VA_HEAP = -1,
   PANVK_EXEC_VA_HEAP = 0,
   PANVK_NO_EXEC_VA_HEAP,
   PANVK_FIXED_VA_HEAP,
   PANVK_VA_HEAP_COUNT,
};

struct panvk_va_heap {
   struct util_vma_heap heap;
   uint64_t start;
   uint64_t end;
};

struct panvk_device {
   struct vk_device vk;

   struct {
      simple_mtx_t lock;
      struct panvk_va_heap heaps[PANVK_VA_HEAP_COUNT];
   } as;

   struct {
      struct pan_kmod_vm *vm;
      struct pan_kmod_dev *dev;
      struct pan_kmod_allocator allocator;
   } kmod;

   struct panvk_priv_bo *tiler_heap;
   /* LOCAL (Valkyrie V4): more tiler heaps on v9 JM; tiling batches take
    * tiler_heap and these in turn, so consecutive batches can overlap on
    * the GPU. Two (three heaps) on a kernel that allows a file only three
    * jobs on the GPU, more where the kernel says it takes more
    * (jm_bound_jobs false), see panvk_per_arch(create_device) and
    * cmd_prepare_tiler_context. */
#define PANVK_JM_MAX_TILER_HEAPS 8
   struct panvk_priv_bo *tiler_heap_alt[PANVK_JM_MAX_TILER_HEAPS - 1];
   uint32_t tiler_heap_alt_count;
   /* The submit path has to keep the jobs of a queue on the GPU to three
    * (RP4-25), see panvk_queue_submit_batch(). */
   bool jm_bound_jobs;
   /* LOCAL (Valkyrie, RP4-59): the kernel takes the rp4pro job bits that
    * skip the per-job cache clean+invalidate, see gpu_queue_submit. */
   bool jm_skip_cache_flush;
   struct panvk_priv_bo *sample_positions;

   struct {
      struct panvk_priv_bo *handlers_bo;
      uint32_t handler_stride;
   } tiler_oom;

   struct vk_meta_device meta;

   struct {
      struct panvk_pool rw;
      struct panvk_pool rw_nc;
      struct panvk_pool exec;
   } mempools;

   struct {
      util_once_flag blackhole_once;
      struct pan_kmod_bo *blackhole;
   } sparse_mem;

   /* For each subqueue, maximum size of the register dump region needed by
    * exception handlers or functions */
   uint32_t *dump_region_size;

   struct vk_device_dispatch_table cmd_dispatch;

   struct panvk_precomp_cache *precomp_cache;

   struct {
      struct u_trace_context utctx;
#ifdef HAVE_PERFETTO
      struct panvk_utrace_perfetto utp;
#endif
      /* Timestamp + indirect data storage */
      struct util_vma_heap copy_buf_heap;
      struct panvk_priv_bo *copy_buf_heap_bo;
      simple_mtx_t copy_buf_heap_lock;
   } utrace;

   struct panvk_device_draw_context* draw_ctx;

   /* LOCAL (Valkyrie, RP4-78 MK8): JM thread-local storage (shader stack)
    * shared by every batch of the device, one BO per stack size class
    * (bos[shift] holds 16 << shift bytes per thread for every TLS instance
    * of every core), created on first use, freed with the device.
    *
    * The stack address of a thread is base + its TLS instance index (core
    * id, per-core instance) times the per-thread size. A core gives an
    * instance to one thread at a time, so jobs that run at the same time
    * and use the same base with the same per-thread size never touch the
    * same bytes. That is what lets upstream CSF use one TLS buffer for all
    * jobs of a command buffer, which run concurrently on its subqueues; a
    * class BO is only ever used with its own size, so it holds for
    * batches of any command buffer and any overlap the submit path allows.
    * Before this every batch got its own BO from the command pool, kept
    * for reuse but never freed: Cemu (MK8) piled up ~1000 of them, 5.6 GB.
    * See jm/panvk_vX_cmd_buffer.c:cmd_get_shared_tls(). */
#define PANVK_SHARED_TLS_CLASSES 16
   struct {
      simple_mtx_t lock;
      struct panvk_priv_bo *bos[PANVK_SHARED_TLS_CLASSES];
   } shared_tls;

   /* LOCAL (Valkyrie, valkyrie-perf2): texture descriptor "surfaces"
    * address -> struct panvk_view_map_entry * of every live image view (in
    * the view; image and memory range), so the JM
    * render-pass merge can tell which image a descriptor in a bound set
    * samples (see jm/panvk_vX_cmd_draw.c:jm_merge_draw_hazard()). The image
    * pointer is only compared, never dereferenced. Created on first use. */
   struct {
      simple_mtx_t lock;
      struct hash_table_u64 *ht;
   } view_map;

   struct {
      bool initialized;
      /* Only used on CSF, to synchronize initialization between multiple
       * threads */
      simple_mtx_t init_lock;

      /* Used to propagate errors from poly_heap initialization back to the
       * caller, since the call_once interface does not allow for a fallible
       * initialization function */
      VkResult init_result;

      struct panvk_priv_bo *buffer;

      /* 'struct poly_heap' allocation */
      struct panvk_priv_mem state;
   } poly_heap;

   struct {
      struct pandecode_context *decode_ctx;
   } debug;

   /* LOCAL (Valkyrie, RP4-54): the BOs the GPU may access (device memory and
    * driver BOs, not the growable tiler heaps), so the JM submit path can
    * list them all, see panvk_queue_refresh_live_bos(). Only kept when
    * enabled (JM). gen changes whenever the set or the sharing of one of its
    * BOs changes. */
   struct {
      simple_mtx_t lock;
      struct util_dynarray bos; /* struct pan_kmod_bo * */
      uint64_t gen;
      bool enabled;
   } live_bos;

   struct {
      struct u_printf_ctx ctx;
      struct panvk_priv_bo *bo;
   } printf;

   union {
      struct {
         struct {
            uint8_t count;
            uint8_t iter_count;
            uint16_t all_mask;
            uint16_t all_iters_mask;
         } sb;
      } csf;
   };

   int drm_fd;
};

VK_DEFINE_HANDLE_CASTS(panvk_device, vk.base, VkDevice, VK_OBJECT_TYPE_DEVICE)

static inline struct panvk_device *
to_panvk_device(struct vk_device *dev)
{
   return container_of(dev, struct panvk_device, vk);
}

static inline void
panvk_address_binding_report(struct panvk_device *dev,
                             struct vk_object_base *object, uint64_t base,
                             uint64_t size, VkDeviceAddressBindingTypeEXT type)
{
   vk_address_binding_report(dev->vk.physical->instance,
                             object ? object : &dev->vk.base, base, size, type);
}

static inline uint32_t
panvk_device_adjust_bo_flags(const struct panvk_device *device,
                             uint32_t bo_flags)
{
   struct panvk_physical_device *pdev =
      to_panvk_physical_device(device->vk.physical);

   /* Dumping of GPU buffers messes up with CPU caches by loading buffers
    * into cachelines which are sometimes assumed to be invalidated by the
    * rest of the code. We could explicitly invalidate after a dump, but
    * this is simpler to just disable cached-mappings when PANVK_DEBUG="dump".
    * Tracing has the same fundamental issue, but we'll take care of that
    * at the desc/CS pools level.
    */
   const bool allow_wb_mmap =
      (pdev->kmod.dev->props.supported_bo_flags & PAN_KMOD_BO_FLAG_WB_MMAP) &&
      !PANVK_DEBUG(DUMP) && !PANVK_DEBUG(NO_WB_MMAP);

   if (!allow_wb_mmap)
      bo_flags &= ~PAN_KMOD_BO_FLAG_WB_MMAP;

   if (PANVK_DEBUG(DUMP) || PANVK_DEBUG(TRACE))
      bo_flags &= ~PAN_KMOD_BO_FLAG_NO_MMAP;

   if (!(device->kmod.dev->props.supported_bo_flags &
         PAN_KMOD_BO_FLAG_GPU_UNCACHED))
      bo_flags &= ~PAN_KMOD_BO_FLAG_GPU_UNCACHED;

   return bo_flags;
}

static inline uint64_t
panvk_get_gpu_page_size(const struct panvk_device *device)
{
   return (uint64_t)1 << (ffsll(device->kmod.vm->pgsize_bitmap) - 1);
}

static inline enum panvk_va_heap_id
panvk_va_heap_fallback(enum panvk_va_heap_id heap)
{
   switch (heap) {
   /* Non-executable objects can live in the executable heap if there's no space
    * left in the non-executable one. */
   case PANVK_NO_EXEC_VA_HEAP:
      return PANVK_EXEC_VA_HEAP;

   case PANVK_FIXED_VA_HEAP:
   case PANVK_EXEC_VA_HEAP:
   default:
      return PANVK_INVALID_VA_HEAP;
   }
}

static inline uint64_t
panvk_as_alloc(struct panvk_device *device, enum panvk_va_heap_id heap,
               uint64_t size, uint64_t alignment)
{
   uint64_t address = 0;

   simple_mtx_lock(&device->as.lock);
   while (address == 0 && heap != PANVK_INVALID_VA_HEAP) {
      address =
         util_vma_heap_alloc(&device->as.heaps[heap].heap, size, alignment);
      heap = panvk_va_heap_fallback(heap);
   }
   simple_mtx_unlock(&device->as.lock);

   return address;
}

static inline uint64_t
panvk_as_alloc_fixed_address(struct panvk_device *device, uint64_t address,
                             uint64_t size)
{
   simple_mtx_lock(&device->as.lock);
   bool alloc_result = util_vma_heap_alloc_addr(
      &device->as.heaps[PANVK_FIXED_VA_HEAP].heap, address, size);
   simple_mtx_unlock(&device->as.lock);
   return alloc_result ? address : 0;
}

static inline void
panvk_as_free(struct panvk_device *device, uint64_t address, uint64_t size)
{
   struct panvk_va_heap *heap = NULL;

   for (uint32_t i = 0; i < ARRAY_SIZE(device->as.heaps); i++) {
      if (address >= device->as.heaps[i].start && address < device->as.heaps[i].end) {
         heap = &device->as.heaps[i];
         break;
      }
   }

   assert(heap);

   simple_mtx_lock(&device->as.lock);
   util_vma_heap_free(&heap->heap, address, size);
   simple_mtx_unlock(&device->as.lock);
}

struct vk_queue;
struct vk_queue_submit;

void panvk_device_track_bo(struct panvk_device *dev, struct pan_kmod_bo *bo);
void panvk_device_untrack_bo(struct panvk_device *dev, struct pan_kmod_bo *bo);
void panvk_device_live_bos_changed(struct panvk_device *dev);

VkResult panvk_create_bind_queue(struct panvk_device *dev,
                                 const VkDeviceQueueCreateInfo *create_info,
                                 uint32_t queue_idx,
                                 struct vk_queue **out_queue);
void panvk_destroy_bind_queue(struct vk_queue *vk_queue);
VkResult panvk_bind_queue_submit(struct vk_queue *vk_queue,
                                 struct vk_queue_submit *vk_submit);
VkResult panvk_bind_queue_check_status(struct vk_queue *vk_queue);
VkResult panvk_queue_vm_bind(struct vk_queue *vk_queue,
                             struct vk_queue_submit *vk_submit,
                             uint32_t syncobj_handle);

#if PAN_ARCH
VkResult
panvk_per_arch(create_device)(struct panvk_physical_device *physical_device,
                              const VkDeviceCreateInfo *pCreateInfo,
                              const VkAllocationCallbacks *pAllocator,
                              VkDevice *pDevice);

void panvk_per_arch(destroy_device)(struct panvk_device *device,
                                    const VkAllocationCallbacks *pAllocator);

static inline VkResult
panvk_common_check_status(struct panvk_device *dev)
{
   return vk_check_printf_status(&dev->vk, &dev->printf.ctx);
}

VkResult panvk_per_arch(device_check_status)(struct vk_device *vk_dev);

#if PAN_ARCH >= 10
VkResult panvk_per_arch(init_tiler_oom)(struct panvk_device *device);
#endif

VkResult panvk_per_arch(device_init_poly_heap)(struct panvk_device *dev);
#endif

#endif
