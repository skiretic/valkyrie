/*
 * Copyright © 2021 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#ifndef PANVK_CMD_BUFFER_H
#define PANVK_CMD_BUFFER_H

#ifndef PAN_ARCH
#error "PAN_ARCH must be defined"
#endif

#include <stdint.h>

#include "vulkan/runtime/vk_command_buffer.h"

#include "panvk_cmd_desc_state.h"
#include "panvk_cmd_dispatch.h"
#include "panvk_cmd_draw.h"
#include "panvk_cmd_push_constant.h"
#include "panvk_descriptor_set.h"
#include "panvk_descriptor_set_layout.h"
#include "panvk_device.h"
#include "panvk_macros.h"
#include "panvk_mempool.h"
#include "panvk_shader.h"

#include "pan_jc.h"

#include "util/list.h"

#include "genxml/gen_macros.h"

struct panvk_batch {
   struct list_head node;
   struct util_dynarray jobs;
   struct util_dynarray event_ops;
   struct pan_jc vtc_jc;
   struct pan_jc frag_jc;
   struct {
      struct pan_ptr desc;
      uint32_t desc_stride;
      uint32_t bo_count;

      /* One slot per color, two more slots for the depth/stencil buffers. */
      struct pan_kmod_bo *bos[MAX_RTS + 2];
      uint32_t layer_count;
   } fb;
   struct {
      struct pan_kmod_bo *src, *dst;
   } blit;
   struct pan_ptr tls;
   struct {
      struct pan_tiler_context ctx;
      struct pan_ptr heap_desc;
      struct pan_ptr ctx_descs;
      struct mali_tiler_heap_packed heap_templ;
      struct mali_tiler_context_packed ctx_templ;
   } tiler;
   struct pan_tls_info tlsinfo;
   unsigned wls_total_size;
   struct util_dynarray job_tmpl_blob;
   struct util_dynarray job_tmpl_sizes;
   bool issued;
   bool needs_cycle_count;

   /* LOCAL (Valkyrie, RP4-59): the batch writes memory the host may poll
    * without waiting for a fence (query availability and results, written
    * by WRITE_VALUE jobs), so its jobs keep the end-of-job cache clean, see
    * panvk_per_arch(gpu_queue_submit). */
   bool host_reads;

   /* LOCAL (Valkyrie V4): no dependency recorded between the previous batch
    * and this one needs this batch's vertex/tiler chain to wait for earlier
    * fragment work, see panvk_cmd_buffer::state.jm_no_frag_dep. */
   bool no_frag_dep;

   /* Tiler heap used by this batch (device->tiler_heap or its alternate). */
   struct panvk_priv_bo *tiler_heap;

   /* LOCAL (Valkyrie V5): estimated tiler heap bytes the direct draws of
    * this batch need on v9, see jm_heap_bytes_per_vertex(). */
   uint64_t jm_heap_est;
   /* LOCAL (Valkyrie, RP4-71): index in vtc_jc of the last job that reads
    * or writes the transform feedback offsets (counter copies, pre-GS
    * programs, byte-count draws), 0 = none: the next one depends on it. */
   unsigned jm_xfb_last_job;

   /* LOCAL (Valkyrie, RP4-72): the poly heap (GS/restart allocations) is
    * reset once per batch on v9, see cmd_init_poly_heap(). jm_poly_heap_ready
    * = this batch already has its reset job (index jm_poly_heap_job, which
    * every heap user of the batch depends on), or continues the allocations
    * of the previous batch (job 0). jm_poly_est = CPU estimate of the heap
    * bytes the batch's GS draws allocate. */
   bool jm_poly_heap_ready;
   unsigned jm_poly_heap_job;
   uint64_t jm_poly_est;
   /* LOCAL (Valkyrie, RP4-93): the batch holds a tessellation draw and was
    * charged the tessellation share of its tiler heap budget (the
    * tessellator output is only bounded on the GPU, see
    * panlib_jm_prefix_sum_tess()). */
   bool jm_tess_reserved;
   /* LOCAL (Valkyrie, RP4-93): CPU estimate of the indices the batch's
    * direct tessellation draws emit (jm_tess_draw_indices()); a draw that
    * would take it past jm_tess_max_indices() closes the batch first. */
   uint64_t jm_tess_indices;
   /* LOCAL (Valkyrie, RP4-93): the tessellation draws of a "run" (the
    * batch's draws since the run began, see jm_tess_run_begin(); a pipeline
    * barrier ends it) have their compute stages moved stage by stage to the
    * front of the run, so the stages of many draws run side by side
    * (jm_tess_hoist()). jm_tess_pt[s] = last job (CPU header) of stage s's
    * region. */
   void *jm_tess_pt[6];
   bool jm_tess_run;
   /* The batch's last panlib_jm_prefix_sum_tess job, which the next one
    * waits on: they share the batch's workgroup local storage. */
   unsigned jm_tess_prefix_job;
};

enum panvk_cmd_event_op_type {
   PANVK_EVENT_OP_SET,
   PANVK_EVENT_OP_RESET,
   PANVK_EVENT_OP_WAIT,
};

struct panvk_cmd_event_op {
   enum panvk_cmd_event_op_type type;
   struct panvk_event *event;
};

struct panvk_cmd_buffer {
   struct vk_command_buffer vk;
   bool one_time_submit;

   struct panvk_pool desc_pool;
   struct panvk_pool varying_pool;
   struct panvk_pool tls_pool;
   /* LOCAL (Valkyrie): bit N set = a batch uses device->shared_tls.bos[N],
    * which the submit path then lists. */
   uint32_t shared_tls_mask;

   /* LOCAL (Valkyrie, RP4-93): the direct tessellation draws recorded, read
    * back when the command buffer is reset or destroyed (the GPU is done
    * with it then) to learn each TCS's indices per patch, see
    * cmd_jm_tess_feedback(). */
   struct util_dynarray jm_tess_feedback;
   struct list_head batches;
   struct list_head push_sets;
   struct panvk_batch *cur_batch;

   struct {
      struct panvk_cmd_graphics_state gfx;
      struct panvk_cmd_compute_state compute;
      struct panvk_push_constant_state push_constants;
      uint64_t descriptor_buffers[MAX_SETS];
      bool uses_poly_heap;

      /* LOCAL (Valkyrie V4): true when nothing recorded since the last batch
       * was opened requires the vertex/tiler chain of the next batch to wait
       * for fragment work submitted before it. Zero (the reset state) is the
       * conservative value. */
      bool jm_no_frag_dep;

      /* LOCAL (Valkyrie, valkyrie-perf): a barrier recorded earlier in this
       * command buffer orders attachment writes of fragment work before the
       * pre-rasterization shader stages, and no batch has waited for that
       * fragment work since. The first draw whose vertex or geometry shader
       * can read such memory (see pan_shader_info::reads_ordered_mem) or
       * writes memory turns it into a real dependency of its batch
       * (batch->no_frag_dep = false); draws whose shaders cannot see the
       * attachments overlap the earlier fragment jobs. See
       * CmdPipelineBarrier2. */
      bool jm_vs_frag_dep;

      /* Picks the tiler heap of the next batch that tiles. */
      uint32_t jm_tiler_heap_idx;

      /* LOCAL (Valkyrie, valkyrie-perf2): render-pass merge (v9). Cemu ends
       * its LOAD/STORE pass after almost every draw and puts a barrier from
       * the attachment outputs to the next pass's shaders and tests between
       * the two, so every draw became a batch with its own vertex/tiler and
       * fragment job that loaded and stored the whole framebuffer. When the
       * next pass uses the same attachments with LOAD/STORE and only such
       * barriers come in between, the pass continues the open batch
       * instead (CmdEndRendering2KHR leaves it open, CmdBeginRendering takes
       * it). Tile order keeps the attachment accesses ordered; a draw whose
       * shaders may read an attachment written by an earlier pass of the
       * batch (texture descriptors in its bound sets, untracked memory
       * reads) splits the batch first. PANVK_DEBUG=no_rp_merge turns it
       * off. */
      struct panvk_cmd_buffer_jm_merge_state {
         /* cur_batch belongs to the last ended pass and may continue. Any
          * cmd_close_batch() clears it. */
         bool open;
         /* The last pass's rendering info passed jm_merge_sig(). */
         bool sig_valid;
         /* cur_batch holds more than one pass. */
         bool merged;
         /* The current pass was merged: its provoking vertex mode (one per
          * batch on v9) still is the one an earlier pass committed to. The
          * first application draw clears it, splitting the batch if it
          * wants the other mode (see jm_merge_pv_split()). */
         bool pv_carried;
         /* Attachments written by draws of cur_batch: bits 0-7 colour
          * targets, 8 depth, 9 stencil. prev = by earlier passes of the
          * batch, cur = by the current pass. */
         uint16_t written_prev, written_cur;
         /* Buffer copies inside the open batch (v9, see CmdCopyMemoryKHR):
          * copy_window = only barriers into transfer since the pass ended;
          * copy_done = a copy went into the batch since; copy_append = the
          * dispatches of the current copy go into the batch. */
         bool copy_window, copy_done, copy_append;
         /* GPU address ranges the fragment shaders of cur_batch's draws may
          * read (descriptors of the bound sets, merged hulls), or
          * fs_unknown. A copy into the batch must not write them: it runs
          * before the batch's fragment job. */
         bool fs_unknown;
         uint8_t fs_range_count;
         struct {
            uint64_t lo, hi;
         } fs_ranges[16];
         struct panvk_jm_merge_sig {
            VkRect2D area;
            VkRenderingFlags flags;
            uint32_t color_count;
            struct panvk_jm_merge_att {
               VkImageView view;
               VkImageLayout layout;
               VkAttachmentLoadOp load;
               VkAttachmentStoreOp store;
               VkRenderingAttachmentFlagsKHR att_flags;
            } att[MAX_RTS + 2];
         } sig;
      } jm_merge;

      /* LOCAL (Valkyrie, valkyrie-perf2): compute fold (v9). cur_batch holds
       * only the compute job of the last dispatch (Cemu: a 1 KB
       * vkCmdCopyBuffer, done with a compute shader, before almost every
       * other pass). The next render pass continues that batch behind a
       * NULL barrier job instead of submitting it as a kernel job of its
       * own; buffer and memory barriers in between stay in the batch. Any
       * cmd_close_batch() clears it. PANVK_DEBUG=no_copy_fold turns it
       * off. */
      bool jm_compute_open;

      /* LOCAL (Valkyrie, RP4-71): the pipeline statistics query that is
       * active, if any: the reports of its first query (one 64-bit report
       * per statistic, in bit order) and its statistics. fs_oq: the
       * fragment shader invocations report is the occlusion counter
       * (state.gfx.occlusion_query), because no occlusion query is active.
       * Secondaries are replayed into the primary (vk_cmd_queue), so this
       * also covers inherited queries. */
      struct {
         uint64_t addr;
         VkQueryPipelineStatisticFlags flags;
         bool fs_oq;
         /* While an occlusion query owns the counter: its report, and a
          * snapshot of it taken when the overlap began (0 = none). */
         uint64_t oq_src, oq_snap;
      } jm_stats;
   } state;
};

/* Address of the report of one pipeline statistic of the active query, or 0
 * if it is not counted. */
static inline uint64_t
panvk_cmd_jm_stat_addr(const struct panvk_cmd_buffer *cmdbuf,
                       VkQueryPipelineStatisticFlagBits bit)
{
   const VkQueryPipelineStatisticFlags flags = cmdbuf->state.jm_stats.flags;

   if (!cmdbuf->state.jm_stats.addr || !(flags & bit))
      return 0;

   return cmdbuf->state.jm_stats.addr +
          8 * __builtin_popcount(flags & (bit - 1));
}

/* Something was recorded that the next batch's vertex/tiler work may depend
 * on through fragment work of earlier batches. */
static inline void
panvk_cmd_jm_add_frag_dep(struct panvk_cmd_buffer *cmdbuf)
{
   cmdbuf->state.jm_no_frag_dep = false;
}

VK_DEFINE_HANDLE_CASTS(panvk_cmd_buffer, vk.base, VkCommandBuffer,
                       VK_OBJECT_TYPE_COMMAND_BUFFER)

#define panvk_cmd_buffer_obj_list_init(cmdbuf, list_name)                      \
   list_inithead(&(cmdbuf)->list_name)

#define panvk_cmd_buffer_obj_list_cleanup(cmdbuf, list_name)                   \
   do {                                                                        \
      struct panvk_cmd_pool *__pool =                                          \
         container_of(cmdbuf->vk.pool, struct panvk_cmd_pool, vk);             \
      list_splicetail(&(cmdbuf)->list_name, &__pool->list_name);               \
   } while (0)

#define panvk_cmd_buffer_obj_list_reset(cmdbuf, list_name)                     \
   do {                                                                        \
      struct panvk_cmd_pool *__pool =                                          \
         container_of(cmdbuf->vk.pool, struct panvk_cmd_pool, vk);             \
      list_splicetail(&(cmdbuf)->list_name, &__pool->list_name);               \
      list_inithead(&(cmdbuf)->list_name);                                     \
   } while (0)

static inline struct panvk_descriptor_state *
panvk_cmd_get_desc_state(struct panvk_cmd_buffer *cmdbuf,
                         VkPipelineBindPoint bindpoint)
{
   switch (bindpoint) {
   case VK_PIPELINE_BIND_POINT_GRAPHICS:
      return &cmdbuf->state.gfx.desc_state;

   case VK_PIPELINE_BIND_POINT_COMPUTE:
      return &cmdbuf->state.compute.desc_state;

   default:
      assert(!"Unsupported bind point");
      return NULL;
   }
}

extern const struct vk_command_buffer_ops panvk_per_arch(cmd_buffer_ops);

struct panvk_batch *
   panvk_per_arch(cmd_open_batch)(struct panvk_cmd_buffer *cmdbuf);

void panvk_per_arch(cmd_close_batch)(struct panvk_cmd_buffer *cmdbuf);

#if PAN_ARCH == 9
void panvk_per_arch(cmd_jm_tess_feedback)(struct panvk_cmd_buffer *cmdbuf);
#endif

#if PAN_ARCH == 9
/* LOCAL (Valkyrie, valkyrie-perf2): CmdCopyMemoryKHR around vk_meta: put
 * the copy's dispatches into the batch left open for a render-pass merge
 * when that is safe (see state.jm_merge). */
void panvk_per_arch(cmd_jm_copy_merge_begin)(
   struct panvk_cmd_buffer *cmdbuf, const VkCopyDeviceMemoryInfoKHR *info);
void panvk_per_arch(cmd_jm_copy_merge_end)(struct panvk_cmd_buffer *cmdbuf);
#endif

/* LOCAL (Valkyrie, valkyrie-perf2): close the batch a render-pass merge
 * left open, before anything that would add jobs to the current batch
 * outside a render pass. See panvk_cmd_buffer::state.jm_merge. */
static inline void
panvk_cmd_jm_merge_flush(struct panvk_cmd_buffer *cmdbuf)
{
   if (cmdbuf->state.jm_merge.open || cmdbuf->state.jm_compute_open)
      panvk_per_arch(cmd_close_batch)(cmdbuf);
}

VkResult panvk_per_arch(cmd_alloc_fb_desc)(struct panvk_cmd_buffer *cmdbuf);

VkResult panvk_per_arch(cmd_alloc_tls_desc)(struct panvk_cmd_buffer *cmdbuf,
                                            bool gfx);

VkResult
   panvk_per_arch(cmd_prepare_tiler_context)(struct panvk_cmd_buffer *cmdbuf,
                                             uint32_t layer_idx);

#if PAN_ARCH == 9
void panvk_per_arch(cmd_update_tiler_provoking_vertex)(
   struct panvk_cmd_buffer *cmdbuf);
#endif

/* Writes the tiler context of one layer of a batch from the batch template.
 *
 * A JM batch has one tiler context per layer and issues every draw once per
 * layer, each copy binning into that layer's context; the FBD of layer N
 * points at context N. On Valhall the tiler bins a primitive into the
 * primitive list gl_Layer + layer_offset of the context and drops it when
 * that is outside [0, layer_count), and the FBD picks the list to read with
 * internal_layer_index. Context N therefore covers the single layer N
 * (layer_offset = -N), so the copy of a draw for layer N keeps only its
 * gl_Layer == N primitives, and the FBD reads list 0
 * (pan_tiler_context.valhall.layer_offset = N, see
 * cmd_prepare_tiler_context()). With offset 0 in every context, layer N > 0
 * read list N of a one-list context: garbage pointers, GPU page faults and
 * job timeouts on every layered render (3D and array blits, mipmap
 * generation, layered clears). */
static inline void
panvk_per_arch(cmd_init_layer_tiler_ctx)(
   struct mali_tiler_context_packed *dst,
   const struct mali_tiler_context_packed *templ, uint32_t layer)
{
   *dst = *templ;
#if PAN_ARCH >= 9
   struct mali_tiler_context_packed layer_desc;

   pan_pack(&layer_desc, TILER_CONTEXT, cfg) {
      /* Only word 4 is used; the size keeps the pack asserts of a debug
       * build quiet (the fields are stored minus one). */
      cfg.fb_width = 1;
      cfg.fb_height = 1;
      cfg.layer_count = 1;
      cfg.layer_offset = -(int32_t)layer;
   }

   /* Layer count and layer offset are the only fields of word 4. */
   dst->opaque[4] = layer_desc.opaque[4];
#endif
}

void panvk_per_arch(cmd_bind_shaders)(struct vk_command_buffer *vk_cmd,
                                      uint32_t stage_count,
                                      const mesa_shader_stage *stages,
                                      struct vk_shader **const shaders);

/* If a job was added to reset the heap, it's job id is returned in 'job_id'
 * so that it can be used in dependencies */
VkResult panvk_per_arch(cmd_init_poly_heap)(struct panvk_cmd_buffer *cmdbuf,
                                            unsigned *job_id);

#endif
