/*
 * Copyright © 2024 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#include "util/os_time.h"

#include "libpan_dgc.h"
#include "nir_builder.h"

#include "vk_log.h"
#include "vk_meta.h"
#include "vk_pipeline.h"

#include "genxml/gen_macros.h"

#include "panvk_buffer.h"
#include "panvk_cmd_alloc.h"
#include "panvk_cmd_buffer.h"
#include "panvk_cmd_meta.h"
#include "panvk_cmd_precomp.h"
#include "panvk_device.h"
#include "panvk_entrypoints.h"
#include "panvk_macros.h"
#include "panvk_query_pool.h"

#include "libpan.h"

static nir_def *
panvk_nir_query_report_dev_addr(nir_builder *b, nir_def *pool_addr,
                                nir_def *query_stride, nir_def *query)
{
   return nir_iadd(b, pool_addr, nir_umul_2x32_64(b, query, query_stride));
}

static nir_def *
panvk_nir_available_dev_addr(nir_builder *b, nir_def *available_addr,
                             nir_def *query)
{
   nir_def *offset = nir_imul_imm(b, query, sizeof(uint32_t));
   return nir_iadd(b, available_addr, nir_u2u64(b, offset));
}

static void
panvk_emit_write_job(struct panvk_cmd_buffer *cmd, struct panvk_batch *batch,
                     enum mali_write_value_type type, uint64_t addr,
                     uint64_t value)
{
   struct pan_ptr job =
      pan_pool_alloc_desc(&cmd->desc_pool.base, WRITE_VALUE_JOB);

   pan_section_pack(job.cpu, WRITE_VALUE_JOB, PAYLOAD, payload) {
      payload.type = type;
      payload.address = addr;
      payload.immediate_value = value;
   };

   pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_WRITE_VALUE, true, false, 0, 0,
                  &job, false);
   util_dynarray_append(&batch->jobs, job.cpu);
   batch->host_reads = true;
}

/* Queries written inside a multiview render pass take one slot per view.
 * render.view_mask keeps the mask of the last pass after vkCmdEndRendering,
 * so outside a pass it must not count: a timestamp or query recorded after
 * a multiview pass would write past its query (out of the pool for the last
 * one). */
static uint32_t
query_view_count(const struct panvk_cmd_buffer *cmd)
{
   if (!cmd->state.gfx.render.in_render_pass)
      return 1;

   return MAX2(1, util_bitcount(cmd->state.gfx.render.view_mask));
}

static struct panvk_batch *
open_batch(struct panvk_cmd_buffer *cmd, bool *had_batch)
{
   /* LOCAL (Valkyrie, valkyrie-perf2): not into a pass left open for a
    * render-pass merge. */
   panvk_cmd_jm_merge_flush(cmd);

   bool res = cmd->cur_batch != NULL;

   if (!res)
      panvk_per_arch(cmd_open_batch)(cmd);

   *had_batch = res;

   return cmd->cur_batch;
}

static void
close_batch(struct panvk_cmd_buffer *cmd, bool had_batch)
{
   if (!had_batch)
      panvk_per_arch(cmd_close_batch)(cmd);
}

#if PAN_ARCH == 9
/* LOCAL (Valkyrie, RP4-71): an occlusion query and a statistics query that
 * counts fragment shader invocations start to overlap; the occlusion query
 * keeps the counter (see panlib_jm_oq_snapshot()). Barrier job: after the
 * write jobs that zeroed the reports. */
static void
jm_stats_oq_overlap_begin(struct panvk_cmd_buffer *cmd, uint64_t oq_report)
{
   struct pan_ptr snap = panvk_cmd_alloc_dev_mem(cmd, desc, 8, 8);
   if (!snap.gpu)
      return;

   const struct panlib_jm_oq_snapshot_args args = {
      .snap = snap.gpu,
      .oq = oq_report,
   };
   struct panvk_precomp_ctx precomp_ctx = panvk_per_arch(precomp_cs)(cmd);
   panlib_jm_oq_snapshot_struct(&precomp_ctx, panlib_1d(1),
                                PANLIB_BARRIER_JM_BARRIER, args);
   cmd->state.jm_stats.oq_src = oq_report;
   cmd->state.jm_stats.oq_snap = snap.gpu;
}

/* The overlap ends: add what the occlusion counter counted meanwhile to the
 * fragment shader invocations. Called after the batch was closed, so the
 * fragment jobs are done. */
static void
jm_stats_oq_overlap_end(struct panvk_cmd_buffer *cmd)
{
   const uint64_t fs_addr = panvk_cmd_jm_stat_addr(
      cmd, VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT);

   if (cmd->state.jm_stats.oq_snap && fs_addr) {
      const struct panlib_jm_oq_delta_args args = {
         .fs = fs_addr,
         .oq = cmd->state.jm_stats.oq_src,
         .snap = cmd->state.jm_stats.oq_snap,
      };
      struct panvk_precomp_ctx precomp_ctx = panvk_per_arch(precomp_cs)(cmd);
      panlib_jm_oq_delta_struct(&precomp_ctx, panlib_1d(1),
                                PANLIB_BARRIER_JM_BARRIER, args);
   }
   cmd->state.jm_stats.oq_src = 0;
   cmd->state.jm_stats.oq_snap = 0;
}
#endif

#if PAN_ARCH == 9
/* LOCAL (Valkyrie, RP4-71): end the batch holding a kernel that adds to a
 * query report and open the one that writes its availability: the end flush
 * of the first makes the sum visible, and the second must wait for it.
 * cmd_open_batch() leaves no_frag_dep set (the frag dep at the top of End
 * went to the batch just closed), so the new batch could be vtc_indep (its
 * chain then waits only for an older fragment job) once a later draw gives
 * it a fragment job: clear it. */
static struct panvk_batch *
jm_query_flush_batch(struct panvk_cmd_buffer *cmd, struct panvk_batch *batch)
{
   batch->host_reads = true;
   panvk_per_arch(cmd_close_batch)(cmd);
   batch = panvk_per_arch(cmd_open_batch)(cmd);
   batch->no_frag_dep = false;
   return batch;
}
#endif

static void
panvk_emit_clear_queries(struct panvk_cmd_buffer *cmd,
                         struct panvk_query_pool *pool, bool availaible,
                         uint32_t first_query, uint32_t query_count)
{
   const struct panlib_clear_query_result_args push = {
      .pool_addr = panvk_priv_mem_dev_addr(pool->mem),
      .available_addr = panvk_priv_mem_dev_addr(pool->available_mem),
      .query_stride = pool->query_stride,
      .first_query = first_query,
      .query_count = query_count,
      .report_count = pool->reports_per_query,
      .availaible_value = availaible,
   };

   bool had_batch;
   open_batch(cmd, &had_batch);
   struct panvk_precomp_ctx precomp_ctx = panvk_per_arch(precomp_cs)(cmd);
   /* LOCAL (Valkyrie, RP4-71): a barrier, so a reset recorded after
    * vkCmdCopyQueryPoolResults (same batch) cannot clear the reports before
    * the copy kernel read them (dEQP statistics_query.reset_after_copy). */
   panlib_clear_query_result_struct(&precomp_ctx, panlib_1d(query_count),
                                    PANLIB_BARRIER_JM_BARRIER, push);
   close_batch(cmd, had_batch);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdResetQueryPool)(VkCommandBuffer commandBuffer,
                                  VkQueryPool queryPool, uint32_t firstQuery,
                                  uint32_t queryCount)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmd, commandBuffer);
   /* Query commands execute in submission order. */
   panvk_cmd_jm_add_frag_dep(cmd);
   VK_FROM_HANDLE(panvk_query_pool, pool, queryPool);

   if (queryCount == 0)
      return;

   panvk_emit_clear_queries(cmd, pool, false, firstQuery, queryCount);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdWriteTimestamp2)(VkCommandBuffer commandBuffer,
                                   VkPipelineStageFlags2 stage,
                                   VkQueryPool queryPool, uint32_t query)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmd, commandBuffer);
   /* Query commands execute in submission order. */
   panvk_cmd_jm_add_frag_dep(cmd);
   VK_FROM_HANDLE(panvk_query_pool, pool, queryPool);
   const uint32_t n_views = query_view_count(cmd);

   /* Close to ensure previous work is done before the timestamp is taken */
   bool end_sync = cmd->cur_batch != NULL;
   if (end_sync)
      panvk_per_arch(cmd_close_batch)(cmd);

   bool had_batch;
   struct panvk_batch *batch = open_batch(cmd, &had_batch);
   had_batch |= end_sync;

   for (uint32_t q = query; q < query + n_views; q++) {
      panvk_emit_write_job(cmd, batch, MALI_WRITE_VALUE_TYPE_SYSTEM_TIMESTAMP,
                           panvk_query_report_dev_addr(pool, q), 0);
      panvk_emit_write_job(cmd, batch, MALI_WRITE_VALUE_TYPE_IMMEDIATE_32,
                           panvk_query_available_dev_addr(pool, q), 1);
   }

   batch->needs_cycle_count = true;

   close_batch(cmd, had_batch);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdBeginQueryIndexedEXT)(VkCommandBuffer commandBuffer,
                                        VkQueryPool queryPool, uint32_t query,
                                        VkQueryControlFlags flags,
                                        uint32_t index)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmd, commandBuffer);
   /* Query commands execute in submission order. */
   panvk_cmd_jm_add_frag_dep(cmd);
   VK_FROM_HANDLE(panvk_query_pool, pool, queryPool);
   const uint32_t n_views = query_view_count(cmd);

   assert(index == 0 ||
          pool->vk.query_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT ||
          pool->vk.query_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT);

   bool had_batch;
   struct panvk_batch *batch = open_batch(cmd, &had_batch);
   uint64_t report_addr = panvk_query_report_dev_addr(pool, query);

   switch (pool->vk.query_type) {
   case VK_QUERY_TYPE_OCCLUSION: {
#if PAN_ARCH == 9
      /* The occlusion query takes the counter over from fragment shader
       * invocations (see PIPELINE_STATISTICS below). */
      cmd->state.jm_stats.fs_oq = false;
#endif
      cmd->state.gfx.occlusion_query.ptr = report_addr;
      cmd->state.gfx.occlusion_query.mode = flags & VK_QUERY_CONTROL_PRECISE_BIT
                                               ? MALI_OCCLUSION_MODE_COUNTER
                                               : MALI_OCCLUSION_MODE_PREDICATE;
      gfx_state_set_dirty(cmd, OQ);

      /* From the Vulkan spec:
       *
       *   "When an occlusion query begins, the count of passing samples
       *    always starts at zero."
       *
       */
      for (uint32_t q = query; q < query + n_views; q++) {
         uint64_t addr = panvk_query_report_dev_addr(pool, q);

         for (unsigned i = 0; i < pool->reports_per_query; i++) {
            panvk_emit_write_job(
               cmd, batch, MALI_WRITE_VALUE_TYPE_IMMEDIATE_64,
               addr + i * sizeof(struct panvk_query_report), 0);
         }
      }
#if PAN_ARCH == 9
      if (panvk_cmd_jm_stat_addr(
             cmd, VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT))
         jm_stats_oq_overlap_begin(cmd, report_addr);
#endif
      break;
   }
#if PAN_ARCH == 9
   /* LOCAL (Valkyrie, RP4-71): libpoly's pre-GS program of each draw adds
    * to the two counters (32-bit adds into the low words). */
   case VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT: {
      assert(index < 4);
      for (unsigned i = 0; i < pool->reports_per_query; i++) {
         panvk_emit_write_job(cmd, batch, MALI_WRITE_VALUE_TYPE_IMMEDIATE_64,
                              report_addr +
                                 i * sizeof(struct panvk_query_report),
                              0);
      }
      /* The next pre-GS program waits on the reset. */
      batch->jm_xfb_last_job = batch->vtc_jc.job_index;
      cmd->state.gfx.xfb.query[index] = report_addr;
      break;
   }
   /* LOCAL (Valkyrie, RP4-71): counted by libpoly's pre-GS program (draws
    * with a GS), panlib_jm_pgq_draws, or on the CPU (direct draws without
    * a GS, added at End). See jm_pgq_draw(). */
   case VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT: {
      assert(index < 4);
      panvk_emit_write_job(cmd, batch, MALI_WRITE_VALUE_TYPE_IMMEDIATE_64,
                           report_addr, 0);
      batch->jm_xfb_last_job = batch->vtc_jc.job_index;
      cmd->state.gfx.xfb.pgq[index] = report_addr;
      if (index == 0)
         cmd->state.gfx.xfb.pgq_direct = 0;
      break;
   }
   /* LOCAL (Valkyrie, RP4-71): pipeline statistics. The draw, GS and
    * dispatch paths add to the reports with small kernels (see
    * panlib_jm_draw_stats()); fragment shader invocations are the samples
    * that pass the depth/stencil tests, counted by the occlusion counter
    * when no occlusion query uses it (the counter is per sample and after
    * the tests, so it is an approximation, as the spec allows). */
   case VK_QUERY_TYPE_PIPELINE_STATISTICS: {
      for (uint32_t q = query; q < query + n_views; q++) {
         uint64_t addr = panvk_query_report_dev_addr(pool, q);

         for (unsigned i = 0; i < pool->reports_per_query; i++) {
            panvk_emit_write_job(
               cmd, batch, MALI_WRITE_VALUE_TYPE_IMMEDIATE_64,
               addr + i * sizeof(struct panvk_query_report), 0);
         }
      }

      cmd->state.jm_stats.addr = report_addr;
      cmd->state.jm_stats.flags = pool->vk.pipeline_statistics;

      const uint64_t fs_addr = panvk_cmd_jm_stat_addr(
         cmd, VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT);
      if (fs_addr &&
          cmd->state.gfx.occlusion_query.mode == MALI_OCCLUSION_MODE_DISABLED) {
         cmd->state.gfx.occlusion_query.ptr = fs_addr;
         cmd->state.gfx.occlusion_query.mode = MALI_OCCLUSION_MODE_COUNTER;
         cmd->state.jm_stats.fs_oq = true;
         gfx_state_set_dirty(cmd, OQ);
      } else if (fs_addr) {
         jm_stats_oq_overlap_begin(cmd, cmd->state.gfx.occlusion_query.ptr);
      }
      break;
   }
#endif
   default:
      UNREACHABLE("Unsupported query type");
   }

   close_batch(cmd, had_batch);

#if PAN_ARCH == 9
   /* LOCAL (Valkyrie, RP4-71): the next batch must not overlap the reset
    * above (vtc_indep in panvk_queue_submit_batch()): the counter updates
    * after it, the add at End included, are ordered after that batch. */
   if (pool->vk.query_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT ||
       pool->vk.query_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT ||
       pool->vk.query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS)
      panvk_cmd_jm_add_frag_dep(cmd);
#endif
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdEndQueryIndexedEXT)(VkCommandBuffer commandBuffer,
                                      VkQueryPool queryPool, uint32_t query,
                                      uint32_t index)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmd, commandBuffer);
   /* Query commands execute in submission order. */
   panvk_cmd_jm_add_frag_dep(cmd);
   VK_FROM_HANDLE(panvk_query_pool, pool, queryPool);
   const uint32_t n_views = query_view_count(cmd);

   assert(index == 0 ||
          pool->vk.query_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT ||
          pool->vk.query_type == VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT);

   bool end_sync = cmd->cur_batch != NULL;

   /* Close to ensure we are sync and flush caches */
   if (end_sync)
      panvk_per_arch(cmd_close_batch)(cmd);

   bool had_batch;
   struct panvk_batch *batch = open_batch(cmd, &had_batch);
   had_batch |= end_sync;

   switch (pool->vk.query_type) {
   case VK_QUERY_TYPE_OCCLUSION: {
      cmd->state.gfx.occlusion_query.ptr = 0;
      cmd->state.gfx.occlusion_query.mode = MALI_OCCLUSION_MODE_DISABLED;
#if PAN_ARCH == 9
      if (cmd->state.jm_stats.oq_snap)
         jm_stats_oq_overlap_end(cmd);

      /* Give the counter back to an active statistics query. */
      const uint64_t fs_addr = panvk_cmd_jm_stat_addr(
         cmd, VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT);
      if (fs_addr) {
         cmd->state.gfx.occlusion_query.ptr = fs_addr;
         cmd->state.gfx.occlusion_query.mode = MALI_OCCLUSION_MODE_COUNTER;
         cmd->state.jm_stats.fs_oq = true;
      }
#endif
      gfx_state_set_dirty(cmd, OQ);
      break;
   }
#if PAN_ARCH == 9
   case VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT:
      cmd->state.gfx.xfb.query[index] = 0;
      break;
   case VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT: {
      cmd->state.gfx.xfb.pgq[index] = 0;
      const uint64_t direct = index == 0 ? cmd->state.gfx.xfb.pgq_direct : 0;
      if (direct) {
         struct panvk_precomp_ctx precomp_ctx =
            panvk_per_arch(precomp_cs)(cmd);
         const struct panlib_jm_pgq_add_args args = {
            .counter = panvk_query_report_dev_addr(pool, query),
            .value = (uint32_t)direct,
         };
         panlib_jm_pgq_add_struct(
            &precomp_ctx, panlib_1d_with_jm_deps(1, batch->jm_xfb_last_job, 0),
            PANLIB_BARRIER_NONE, args);

         /* The availability below must not reach memory before the sum. */
         batch = jm_query_flush_batch(cmd, batch);
      }
      if (index == 0)
         cmd->state.gfx.xfb.pgq_direct = 0;
      break;
   }
   case VK_QUERY_TYPE_PIPELINE_STATISTICS: {
      if (cmd->state.jm_stats.oq_snap) {
         jm_stats_oq_overlap_end(cmd);

         /* The availability below must not reach memory before the delta
          * the kernel adds to the report. */
         batch = jm_query_flush_batch(cmd, batch);
      }
      if (cmd->state.jm_stats.fs_oq) {
         cmd->state.gfx.occlusion_query.ptr = 0;
         cmd->state.gfx.occlusion_query.mode = MALI_OCCLUSION_MODE_DISABLED;
         gfx_state_set_dirty(cmd, OQ);
      }
      cmd->state.jm_stats.addr = 0;
      cmd->state.jm_stats.flags = 0;
      cmd->state.jm_stats.fs_oq = false;
      break;
   }
#endif
   default:
      UNREACHABLE("Unsupported query type");
   }

   /* Multiview: all views count into the first query, the others read 0 */
   for (uint32_t q = query; q < query + n_views; q++) {
      panvk_emit_write_job(cmd, batch, MALI_WRITE_VALUE_TYPE_IMMEDIATE_32,
                           panvk_query_available_dev_addr(pool, q), 1);
   }

   close_batch(cmd, had_batch);
}

static void
panvk_meta_copy_query_pool_results(struct panvk_cmd_buffer *cmd,
                                   struct panvk_query_pool *pool,
                                   uint32_t first_query, uint32_t query_count,
                                   uint64_t dst_addr, uint64_t dst_stride,
                                   VkQueryResultFlags flags)
{
   const struct panlib_copy_query_result_args push = {
      .pool_addr = panvk_priv_mem_dev_addr(pool->mem),
      .available_addr = panvk_priv_mem_dev_addr(pool->available_mem),
      .query_stride = pool->query_stride,
      .first_query = first_query,
      .query_count = query_count,
      .dst_addr = dst_addr,
      .dst_stride = dst_stride,
      .query_type = pool->vk.query_type,
      .flags = flags,
      .report_count = pool->reports_per_query,
   };

   bool had_batch;
   open_batch(cmd, &had_batch);
   struct panvk_precomp_ctx precomp_ctx = panvk_per_arch(precomp_cs)(cmd);
   /* LOCAL (Valkyrie, RP4-71): a barrier, like the reset (a reset or a
    * statistics add just before must be done). */
   panlib_copy_query_result_struct(&precomp_ctx, panlib_1d(query_count),
                                   PANLIB_BARRIER_JM_BARRIER, push);
   close_batch(cmd, had_batch);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdCopyQueryPoolResults)(
   VkCommandBuffer commandBuffer, VkQueryPool queryPool, uint32_t firstQuery,
   uint32_t queryCount, VkBuffer dstBuffer, VkDeviceSize dstOffset,
   VkDeviceSize stride, VkQueryResultFlags flags)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmd, commandBuffer);
   /* Query commands execute in submission order. */
   panvk_cmd_jm_add_frag_dep(cmd);
   VK_FROM_HANDLE(panvk_query_pool, pool, queryPool);
   VK_FROM_HANDLE(panvk_buffer, dst_buffer, dstBuffer);

   /* XXX: Do we really need that barrier when EndQuery already handle it? */
   if ((flags & VK_QUERY_RESULT_WAIT_BIT) && cmd->cur_batch != NULL) {
      close_batch(cmd, true);
   }

   uint64_t dst_addr = panvk_buffer_gpu_ptr(dst_buffer, dstOffset);
   panvk_meta_copy_query_pool_results(cmd, pool, firstQuery, queryCount,
                                      dst_addr, stride, flags);
}
