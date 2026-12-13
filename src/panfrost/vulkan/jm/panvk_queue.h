/*
 * Copyright © 2021 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#ifndef PANVK_QUEUE_H
#define PANVK_QUEUE_H

#ifndef PAN_ARCH
#error "PAN_ARCH must be defined"
#endif

#include <stdint.h>

#include "panvk_device.h"

#include "util/simple_mtx.h"
#include "util/u_dynarray.h"

#include "vk_queue.h"

struct panvk_gpu_queue {
   struct vk_queue vk;
   uint32_t sync;

   /* Kernel JM context carrying the queue priority, 0 for the default
    * (medium priority) context. */
   uint32_t jm_ctx;

   /* LOCAL (Valkyrie, v9 batch overlap): copies of the out fences of the
    * last PANVK_JM_FRAG_HISTORY fragment jobs submitted on this queue, a ring
    * whose oldest entry is frag_syncs[frag_sync_idx]. An overlapping
    * vertex/tiler chain waits for that one, see panvk_queue_submit_batch().
    * All 0 when batch overlap is off or the kernel needs no bound
    * (panvk_device::jm_bound_jobs false). */
#define PANVK_JM_FRAG_HISTORY 3
   uint32_t frag_syncs[PANVK_JM_FRAG_HISTORY];
   uint32_t frag_sync_idx;

   /* Merged sync_file of the jobs submitted since we last saw them all
    * signaled. The kernel flags the fence of a job that faulted or got
    * killed by the scheduler timeout with an error, which is how we detect
    * device loss on JM. -1 when there's nothing to track. Protected by
    * pending_jobs_lock since check_status() can run from any thread
    * waiting on a fence, concurrently with submits. */
   int pending_jobs_fd;
   simple_mtx_t pending_jobs_lock;

   /* LOCAL (Valkyrie, RP4-54): the GEM handles of panvk_device::live_bos as
    * of live_bos_gen, minus shared BOs; the BO list of the batch being
    * submitted, and the same handles as a bitmask (empty between batches).
    * Only touched by the submit path. */
   struct util_dynarray live_bos; /* uint32_t */
   uint64_t live_bos_gen;
   struct util_dynarray submit_bos; /* uint32_t */
   struct util_dynarray live_bo_mask; /* BITSET_WORD */
};

VK_DEFINE_HANDLE_CASTS(panvk_gpu_queue, vk.base, VkQueue, VK_OBJECT_TYPE_QUEUE)

VkResult panvk_per_arch(create_gpu_queue)(
   struct panvk_device *device, const VkDeviceQueueCreateInfo *create_info,
   uint32_t queue_idx, struct vk_queue **out_queue);
void panvk_per_arch(destroy_gpu_queue)(struct vk_queue *vk_queue);
VkResult panvk_per_arch(gpu_queue_submit)(struct vk_queue *vk_queue,
                                          struct vk_queue_submit *vk_submit);
VkResult panvk_per_arch(gpu_queue_check_status)(struct vk_queue *vk_queue);

#endif
