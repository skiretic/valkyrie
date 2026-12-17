/*
 * Copyright © 2021 Collabora Ltd.
 *
 * Derived from tu_cmd_buffer.c which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 * Copyright © 2015 Intel Corporation
 *
 * SPDX-License-Identifier: MIT
 */

#include "genxml/gen_macros.h"

#include "panvk_buffer.h"
#include "panvk_cmd_alloc.h"
#include "panvk_cmd_buffer.h"
#include "panvk_cmd_desc_state.h"
#include "panvk_cmd_draw.h"
#include "panvk_cmd_frame_shaders.h"
#include "panvk_cmd_pool.h"
#include "panvk_cmd_push_constant.h"
#include "panvk_device.h"
#include "panvk_device_memory.h"
#include "panvk_image.h"
#include "panvk_image_view.h"
#include "panvk_entrypoints.h"
#include "panvk_instance.h"
#include "panvk_meta.h"
#include "panvk_physical_device.h"
#include "panvk_priv_bo.h"

#include "pan_desc.h"
#include "pan_encoder.h"
#include "pan_props.h"
#include "pan_samples.h"

#include "poly/geometry.h"
#include "vk_descriptor_update_template.h"
#include "vk_format.h"
#include "vk_synchronization.h"

#include "util/u_debug.h"

static VkResult
panvk_cmd_prepare_fragment_job(struct panvk_cmd_buffer *cmdbuf, uint64_t fbd)
{
   const struct pan_fb_layout *fb = &cmdbuf->state.gfx.render.fb.layout;
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   struct panvk_batch *batch = cmdbuf->cur_batch;
   struct pan_ptr job_ptr = panvk_cmd_alloc_desc(cmdbuf, FRAGMENT_JOB);

   if (!job_ptr.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   pan_section_pack(job_ptr.cpu, FRAGMENT_JOB, PAYLOAD, payload) {
      assert(pan_fb_bbox_is_valid(fb->tiling_area_px));
      payload.bound_min_x = fb->tiling_area_px.min_x >> MALI_TILE_SHIFT;
      payload.bound_min_y = fb->tiling_area_px.min_y >> MALI_TILE_SHIFT;
      payload.bound_max_x = fb->tiling_area_px.max_x >> MALI_TILE_SHIFT;
      payload.bound_max_y = fb->tiling_area_px.max_y >> MALI_TILE_SHIFT;

      payload.framebuffer = fbd;
   }

   pan_section_pack(job_ptr.cpu, FRAGMENT_JOB, HEADER, header) {
      header.type = MALI_JOB_TYPE_FRAGMENT;
      header.index = 1;
   }

   /* LOCAL (Valkyrie, RP4-59): where the kernel lets the submit path skip
    * the job slot's start/end cache flush (see panvk_submit_flush), the
    * shader cores' texture ("other") caches are no longer invalidated
    * between two fragment jobs, and a pass that samples what the previous
    * pass rendered (PCSX2's draw -> copy -> sample) reads stale texels
    * (GT4 / God of War replays on the handheld). A CACHE_FLUSH job in front
    * of the fragment job cleans and invalidates the load/store caches and
    * invalidates the texture caches of all shader cores; the L2 stays as it
    * is, which is the point of skipping the slot flush. */
   unsigned frag_dep = 0;
   if (dev->jm_skip_cache_flush) {
      struct pan_ptr fl = panvk_cmd_alloc_desc(cmdbuf, CACHE_FLUSH_JOB);

      if (!fl.gpu)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;

      pan_section_pack(fl.cpu, CACHE_FLUSH_JOB, PAYLOAD, cf) {
         cf.clean_shader_core_ls = true;
         cf.invalidate_shader_core_ls = true;
         cf.invalidate_shader_core_other = true;
      }

      frag_dep = pan_jc_add_job(&batch->frag_jc, MALI_JOB_TYPE_CACHE_FLUSH,
                                false, false, 0, 0, &fl, false);
      util_dynarray_append(&batch->jobs, fl.cpu);
   }

   pan_jc_add_job(&batch->frag_jc, MALI_JOB_TYPE_FRAGMENT, false, false,
                  frag_dep, 0, &job_ptr, false);
   util_dynarray_append(&batch->jobs, job_ptr.cpu);
   return VK_SUCCESS;
}

/* LOCAL (Valkyrie, RP4-78 MK8): the stack of a batch comes from the device
 * BO of its stack size class (see panvk_device::shared_tls), not from a
 * new BO per batch. thread_size is the per-thread stack size the batch's
 * LOCAL_STORAGE descriptor gets, total_size the whole buffer for that size.
 * Returns 0 when the caller should fall back to the per-command-buffer
 * pool: no class for that size, or a class too big to keep for the life
 * of the device, or the BO could not be created. */
#define PANVK_SHARED_TLS_MAX_BO_SIZE (256u * 1024 * 1024)

DEBUG_GET_ONCE_BOOL_OPTION(no_shared_tls, "PANVK_NO_SHARED_TLS", false)

static uint64_t
cmd_get_shared_tls(struct panvk_cmd_buffer *cmdbuf, unsigned thread_size,
                   unsigned total_size)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);

   /* Test knob: PANVK_NO_SHARED_TLS=1 restores the per-batch BOs. */
   if (debug_get_option_no_shared_tls())
      return 0;

   /* pan_emit_tls() programs tls_size_log2 = pan_get_stack_shift(size), so
    * every batch of one class uses the same per-thread stride. */
   unsigned shift = pan_get_stack_shift(thread_size);
   if (shift >= PANVK_SHARED_TLS_CLASSES ||
       total_size > PANVK_SHARED_TLS_MAX_BO_SIZE)
      return 0;

   simple_mtx_lock(&dev->shared_tls.lock);
   struct panvk_priv_bo *bo = dev->shared_tls.bos[shift];
   if (!bo) {
      VkResult result = panvk_priv_bo_create(
         dev, total_size,
         panvk_device_adjust_bo_flags(dev, PAN_KMOD_BO_FLAG_NO_MMAP),
         VK_SYSTEM_ALLOCATION_SCOPE_DEVICE, "Shared TLS", &bo);
      if (result != VK_SUCCESS)
         bo = NULL;
      dev->shared_tls.bos[shift] = bo;
   }
   simple_mtx_unlock(&dev->shared_tls.lock);

   if (!bo)
      return 0;

   assert(pan_kmod_bo_size(bo->bo) >= total_size);
   cmdbuf->shared_tls_mask |= BITFIELD_BIT(shift);
   return bo->addr.dev;
}

void
panvk_per_arch(cmd_close_batch)(struct panvk_cmd_buffer *cmdbuf)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;

#if PAN_ARCH == 9
   /* LOCAL (Valkyrie, valkyrie-perf2): see state.jm_merge. A lazy fragment
    * -> vertex dependency resolved in a merged batch waited only for the
    * fragment work before the batch, not for the batch's own earlier passes:
    * the next batch waits for all of it. */
   cmdbuf->state.jm_merge.open = false;
   cmdbuf->state.jm_merge.copy_window = false;
   cmdbuf->state.jm_merge.copy_done = false;
   cmdbuf->state.jm_compute_open = false;
   if (batch && cmdbuf->state.jm_merge.merged)
      panvk_cmd_jm_add_frag_dep(cmdbuf);
#endif

   if (!batch)
      return;

   assert(batch);

   if (!batch->fb.desc.gpu && !batch->vtc_jc.first_job) {
      if (util_dynarray_num_elements(&batch->event_ops,
                                     struct panvk_cmd_event_op) == 0) {
         /* Content-less batch, let's drop it. A dependency it was carrying
          * applies to the next batch. */
         cmdbuf->state.jm_no_frag_dep &= batch->no_frag_dep;
         vk_free(&cmdbuf->vk.pool->alloc, batch);
      } else {
         /* Batch has no jobs but is needed for synchronization, let's add a
          * NULL job so the SUBMIT ioctl doesn't choke on it.
          */
         struct pan_ptr ptr = panvk_cmd_alloc_desc(cmdbuf, JOB_HEADER);

         if (ptr.gpu) {
            util_dynarray_append(&batch->jobs, ptr.cpu);
            pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_NULL, false, false, 0,
                           0, &ptr, false);
         }

         list_addtail(&batch->node, &cmdbuf->batches);
      }
      cmdbuf->cur_batch = NULL;
      return;
   }

   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   struct panvk_physical_device *phys_dev =
      to_panvk_physical_device(dev->vk.physical);

   list_addtail(&batch->node, &cmdbuf->batches);

   if (batch->tlsinfo.tls.size) {
      unsigned thread_tls_alloc =
         pan_query_thread_tls_alloc(&phys_dev->kmod.dev->props);
      unsigned core_id_range =
         pan_query_core_id_range(&phys_dev->kmod.dev->props);

      unsigned size = pan_get_total_stack_size(batch->tlsinfo.tls.size,
                                               thread_tls_alloc, core_id_range);
      batch->tlsinfo.tls.ptr =
         cmd_get_shared_tls(cmdbuf, batch->tlsinfo.tls.size, size);
      if (!batch->tlsinfo.tls.ptr)
         batch->tlsinfo.tls.ptr =
            panvk_cmd_alloc_dev_mem(cmdbuf, tls, size, 4096).gpu;
   }

   if (batch->tlsinfo.wls.size) {
      assert(batch->wls_total_size);
      batch->tlsinfo.wls.ptr =
         panvk_cmd_alloc_dev_mem(cmdbuf, tls, batch->wls_total_size, 4096).gpu;
   }

   if (batch->tls.cpu)
      GENX(pan_emit_tls)(&batch->tlsinfo, batch->tls.cpu);

   if (batch->fb.desc.cpu &&
       (cmdbuf->cur_batch->vtc_jc.first_tiler ||
        cmdbuf->state.gfx.render.fb.needs_store)) {
      panvk_per_arch(cmd_select_tile_size)(cmdbuf);

      /* At this point, we should know sample count and the tile size should
       * have been calculated
       */
      const struct panvk_rendering_state *render = &cmdbuf->state.gfx.render;
      assert(render->fb.layout.sample_count > 0);
      assert(render->fb.layout.tile_size_px > 0);

      const uint8_t sample_count = render->fb.layout.sample_count;
      struct pan_fb_desc_info fbd_info = {
         .fb = &render->fb.layout,
         .load = render->fb.needs_load ? &render->fb.load :
                                         &render->fb.spill.load,
         .store = render->fb.needs_store ? &render->fb.store :
                                           &render->fb.spill.store,
         .sample_pos_array_pointer = dev->sample_positions->addr.dev +
            pan_sample_positions_offset(pan_sample_pattern(sample_count)),
         .provoking_vertex_first =
            cmdbuf->state.gfx.render.first_provoking_vertex != U_TRISTATE_NO,
         .tls = &batch->tlsinfo,
         .tiler_ctx = &batch->tiler.ctx,
      };

      struct pan_fb_frame_shaders fs;
      VkResult result = panvk_per_arch(cmd_get_frame_shaders)(
         cmdbuf, &render->fb.layout, fbd_info.load,
         render->fb.needs_store ? &render->fb.resolve : NULL, &fs);
      if (result != VK_SUCCESS)
         return;

      uint32_t view_mask = cmdbuf->state.gfx.render.view_mask;
      assert(view_mask == 0 || util_bitcount(view_mask) <= batch->fb.layer_count);
      uint32_t enabled_layer_count = view_mask ?
         util_bitcount(view_mask) :
         batch->fb.layer_count;

      const bool has_zs_ext = pan_fb_has_zs(&render->fb.layout);
      for (uint32_t i = 0; i < enabled_layer_count; i++) {
         uint32_t layer_id = (view_mask != 0) ? u_bit_scan(&view_mask) : i;
         VkResult result;

         result = panvk_per_arch(cmd_prepare_tiler_context)(cmdbuf, layer_id);
         if (result != VK_SUCCESS)
            break;

         const struct pan_ptr fbd =
            pan_ptr_offset(batch->fb.desc, batch->fb.desc_stride * layer_id);
         uint64_t tagged_fbd_ptr = fbd.gpu;

         fbd_info.layer = layer_id;
         fbd_info.frame_shaders = fs;
#if PAN_ARCH < 9
         /* Bifrost has one set of 3 pre/post-frame DCDs per layer (the layer
          * index is a push constant). On Valhall the frame shaders read the
          * layer from the FBD's frame argument, so every layer shares the
          * single set that cmd_get_frame_shaders() allocated.
          */
         fbd_info.frame_shaders.dcd_pointer += layer_id * 3 * pan_size(DRAW);
#endif

         const struct pan_fb_descs fb_descs = {
            .fbd = fbd.cpu,
            .zs_crc = has_zs_ext ? fbd.cpu + pan_size(FRAMEBUFFER) : NULL,
            .rts = has_zs_ext ? fbd.cpu + pan_size(FRAMEBUFFER) +
                                   pan_size(ZS_CRC_EXTENSION)
                              : fbd.cpu + pan_size(FRAMEBUFFER),
         };
         tagged_fbd_ptr |= GENX(pan_emit_fb_desc)(&fbd_info, &fb_descs);

         result = panvk_cmd_prepare_fragment_job(cmdbuf, tagged_fbd_ptr);
         if (result != VK_SUCCESS)
            break;
      }

      /* We've now done the load.  Everything from now on should spill */
      cmdbuf->state.gfx.render.fb.needs_load = false;
   }

   cmdbuf->cur_batch = NULL;
}

VkResult
panvk_per_arch(cmd_alloc_fb_desc)(struct panvk_cmd_buffer *cmdbuf)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;

   if (batch->fb.desc.gpu)
      return VK_SUCCESS;

   struct panvk_rendering_state *render = &cmdbuf->state.gfx.render;
   const struct pan_fb_layout *fb = &render->fb.layout;
   bool has_zs_ext = pan_fb_has_zs(fb);
   batch->fb.layer_count = render->layer_count;
   unsigned fbd_size = pan_size(FRAMEBUFFER);

   if (has_zs_ext)
      fbd_size = ALIGN_POT(fbd_size, pan_alignment(ZS_CRC_EXTENSION)) +
                 pan_size(ZS_CRC_EXTENSION);

   fbd_size = ALIGN_POT(fbd_size, pan_alignment(RENDER_TARGET)) +
              (fb->rt_count * pan_size(RENDER_TARGET));

   batch->fb.bo_count = cmdbuf->state.gfx.render.fb.bo_count;
   memcpy(batch->fb.bos, cmdbuf->state.gfx.render.fb.bos,
          batch->fb.bo_count * sizeof(batch->fb.bos[0]));

   batch->fb.desc =
      panvk_cmd_alloc_dev_mem(cmdbuf, desc, fbd_size * batch->fb.layer_count,
                              pan_alignment(FRAMEBUFFER));
   batch->fb.desc_stride = fbd_size;

   return batch->fb.desc.gpu ? VK_SUCCESS : VK_ERROR_OUT_OF_DEVICE_MEMORY;
}

VkResult
panvk_per_arch(cmd_alloc_tls_desc)(struct panvk_cmd_buffer *cmdbuf, bool gfx)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;

   assert(batch);
   if (!batch->tls.gpu) {
      batch->tls = panvk_cmd_alloc_desc(cmdbuf, LOCAL_STORAGE);
      if (!batch->tls.gpu)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }

   return VK_SUCCESS;
}

/* Packs the tiler context template of the current batch from the current
 * rendering state and copies it to every layer's descriptor (CPU writes,
 * before submission). */
static void
emit_tiler_ctx_descs(struct panvk_cmd_buffer *cmdbuf)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   struct panvk_physical_device *phys_dev =
      to_panvk_physical_device(cmdbuf->vk.base.device->physical);
   struct panvk_batch *batch = cmdbuf->cur_batch;
   const struct pan_fb_layout *fb = &cmdbuf->state.gfx.render.fb.layout;
   uint32_t layer_count = cmdbuf->state.gfx.render.layer_count;

   pan_pack(&batch->tiler.ctx_templ, TILER_CONTEXT, cfg) {
      cfg.hierarchy_mask = panvk_select_tiler_hierarchy_mask(
         phys_dev, &cmdbuf->state.gfx, pan_kmod_bo_size(dev->tiler_heap->bo));
      cfg.fb_width = fb->width_px;
      cfg.fb_height = fb->height_px;
      cfg.heap = batch->tiler.heap_desc.gpu;
      cfg.sample_pattern = pan_sample_pattern(fb->sample_count);
#if PAN_ARCH == 9
      cfg.first_provoking_vertex =
         cmdbuf->state.gfx.render.first_provoking_vertex != U_TRISTATE_NO;
#endif
   }

   struct mali_tiler_context_packed *ctxs = batch->tiler.ctx_descs.cpu;

   assert(layer_count > 0);
   for (uint32_t i = 0; i < layer_count; i++) {
      STATIC_ASSERT(
         !(pan_size(TILER_CONTEXT) & (pan_alignment(TILER_CONTEXT) - 1)));

      panvk_per_arch(cmd_init_layer_tiler_ctx)(&ctxs[i],
                                               &batch->tiler.ctx_templ, i);
   }
}

#if PAN_ARCH == 9
/* LOCAL: v9 keeps the provoking vertex mode in the tiler context and the FBD,
 * so a render pass has one mode. When the mode was only chosen provisionally
 * (a vk_meta draw such as vkCmdClearAttachments came first) and the first
 * application draw wants the other mode, re-emit the current batch's tiler
 * context; the FBDs pick the mode up when the batch is closed. */
void
panvk_per_arch(cmd_update_tiler_provoking_vertex)(
   struct panvk_cmd_buffer *cmdbuf)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;

   if (batch && batch->tiler.ctx_descs.cpu)
      emit_tiler_ctx_descs(cmdbuf);
}
#endif

VkResult
panvk_per_arch(cmd_prepare_tiler_context)(struct panvk_cmd_buffer *cmdbuf,
                                          uint32_t layer_idx)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   struct panvk_batch *batch = cmdbuf->cur_batch;
   uint64_t tiler_desc;

   if (batch->tiler.ctx_descs.gpu) {
      tiler_desc =
         batch->tiler.ctx_descs.gpu + (pan_size(TILER_CONTEXT) * layer_idx);
      goto out_set_layer_ctx;
   }

   uint32_t layer_count = cmdbuf->state.gfx.render.layer_count;

   /* Rotate the tiler heap between tiling batches: the tilers of the next
    * batches can then run while the fragment job of this one still reads its
    * heap. Reuse of a heap is ordered by the kernel's implicit fences on the
    * heap BO, which every submit of the batch lists.
    *
    * With H heaps, the vertex/tiler chain of batch N+H waits for the
    * fragment job of batch N. That alone does not bound the jobs of a queue
    * on the GPU (fragment-only batches, RP4-25). Upstream panfrost assumes
    * no more than three per address space (panfrost_mmu_as_get
    * WARN_ON(as_count >= NUM_JOB_SLOTS + 1)): four heaps went past that and
    * ended in scheduler timeouts on the G77. There (dev->jm_bound_jobs)
    * three heaps are used and the submit path makes the bound of three
    * explicit (fragment N running, fragment N+1 queued, vertex/tiler N+2),
    * see panvk_queue_submit_batch(). A kernel that takes two jobs per slot
    * of one file needs no bound, the hardware queue is one, and gets more
    * heaps (panvk_per_arch(create_device), RP4-19). */
   batch->tiler_heap = dev->tiler_heap;
   if (dev->tiler_heap_alt_count) {
      uint32_t idx =
         cmdbuf->state.jm_tiler_heap_idx++ % (dev->tiler_heap_alt_count + 1);
      if (idx)
         batch->tiler_heap = dev->tiler_heap_alt[idx - 1];
   }

   batch->tiler.heap_desc = panvk_cmd_alloc_desc(cmdbuf, TILER_HEAP);
   batch->tiler.ctx_descs =
      panvk_cmd_alloc_desc_array(cmdbuf, layer_count, TILER_CONTEXT);
   if (!batch->tiler.heap_desc.gpu || !batch->tiler.ctx_descs.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   tiler_desc =
      batch->tiler.ctx_descs.gpu + (pan_size(TILER_CONTEXT) * layer_idx);

   pan_pack(&batch->tiler.heap_templ, TILER_HEAP, cfg) {
      cfg.size = pan_kmod_bo_size(batch->tiler_heap->bo);
      cfg.base = batch->tiler_heap->addr.dev;
      cfg.bottom = batch->tiler_heap->addr.dev;
      cfg.top = cfg.base + cfg.size;
   }

   emit_tiler_ctx_descs(cmdbuf);

   memcpy(batch->tiler.heap_desc.cpu, &batch->tiler.heap_templ,
          sizeof(batch->tiler.heap_templ));

out_set_layer_ctx:
   if (PAN_ARCH >= 9) {
      /* The context of layer_idx starts at layer_idx, see
       * cmd_init_layer_tiler_ctx(). */
      batch->tiler.ctx.valhall.desc = tiler_desc;
      batch->tiler.ctx.valhall.layer_offset = layer_idx;
   } else
      batch->tiler.ctx.bifrost.desc = tiler_desc;

   return VK_SUCCESS;
}

struct panvk_batch *
panvk_per_arch(cmd_open_batch)(struct panvk_cmd_buffer *cmdbuf)
{
   assert(!cmdbuf->cur_batch);
   cmdbuf->cur_batch =
      vk_zalloc(&cmdbuf->vk.pool->alloc, sizeof(*cmdbuf->cur_batch), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   cmdbuf->cur_batch->jobs = UTIL_DYNARRAY_INIT;
   cmdbuf->cur_batch->event_ops = UTIL_DYNARRAY_INIT;
   cmdbuf->cur_batch->job_tmpl_blob = UTIL_DYNARRAY_INIT;
   cmdbuf->cur_batch->job_tmpl_sizes = UTIL_DYNARRAY_INIT;
   assert(cmdbuf->cur_batch);
   cmdbuf->cur_batch->no_frag_dep = cmdbuf->state.jm_no_frag_dep;
   cmdbuf->state.jm_no_frag_dep = true;
#if PAN_ARCH == 9
   cmdbuf->state.jm_merge.merged = false;
   cmdbuf->state.jm_merge.written_prev = 0;
   cmdbuf->state.jm_merge.written_cur = 0;
   cmdbuf->state.jm_merge.fs_unknown = false;
   cmdbuf->state.jm_merge.fs_range_count = 0;
#endif
   return cmdbuf->cur_batch;
}

VkResult
panvk_per_arch(cmd_init_poly_heap)(struct panvk_cmd_buffer *cmdbuf,
                                   unsigned *job_id)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   struct panvk_batch *batch = cmdbuf->cur_batch;

#if PAN_ARCH == 9
   /* LOCAL (Valkyrie, RP4-72): reset the heap bottom in every batch that
    * allocates from it, not once per command buffer: nothing frees heap
    * memory, so a command buffer with many GS draws (indirect, multi-draw,
    * primitive restart) ran past the end of the heap (GPU abort in
    * poly_heap_alloc_offs(), VS/GS jobs left NOT_STARTED, device lost).
    *
    * What a batch allocates is only read by its own vertex/tiler chain (the
    * SW VS, GS and rasterization IDVS jobs; fragment jobs never read it),
    * and the vertex/tiler chains of the batches of a command buffer that
    * uses the heap run in order (uses_poly_heap keeps them out of vtc_indep,
    * see panvk_queue_submit_batch()), so a new batch can start from 0.
    *
    * Every heap user of the batch depends on the reset job, not only the
    * first one. cmdbuf->state.uses_poly_heap stays set for the rest of the
    * command buffer (it is the "no vtc_indep" flag at submit time). */
   if (cmdbuf->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY) {
      *job_id = 0;
      return VK_SUCCESS;
   }
   if (batch->jm_poly_heap_ready) {
      *job_id = batch->jm_poly_heap_job;
      return VK_SUCCESS;
   }
#else
   /* The first time poly_heap is used in a primary command buffer, we need to
    * reset the heap bottom position. */
   if (cmdbuf->state.uses_poly_heap ||
       cmdbuf->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY) {
      *job_id = 0;
      return VK_SUCCESS;
   }
#endif

   struct pan_ptr job =
      pan_pool_alloc_desc(&cmdbuf->desc_pool.base, WRITE_VALUE_JOB);
   if (!job.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   pan_section_pack(job.cpu, WRITE_VALUE_JOB, PAYLOAD, payload) {
      payload.type = MALI_WRITE_VALUE_TYPE_IMMEDIATE_32;
      payload.address = panvk_priv_mem_dev_addr(dev->poly_heap.state) +
         offsetof(struct poly_heap, bottom);
      payload.immediate_value = 0;
   }

   *job_id =
      pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_WRITE_VALUE, false, false,
                     0, 0, &job, false);
   util_dynarray_append(&batch->jobs, job.cpu);

#if PAN_ARCH == 9
   batch->jm_poly_heap_ready = true;
   batch->jm_poly_heap_job = *job_id;
#endif
   cmdbuf->state.uses_poly_heap = true;

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
panvk_per_arch(EndCommandBuffer)(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   panvk_per_arch(cmd_close_batch)(cmdbuf);

   panvk_pool_flush_maps(&cmdbuf->desc_pool);

   return vk_command_buffer_end(&cmdbuf->vk);
}

#if PAN_ARCH == 9
/* LOCAL: in-pass barriers without a batch split (Valkyrie V3).
 *
 * Closing the batch inside a render pass writes every attachment back to
 * memory and reloads it in a new batch (plus two more kernel submits and a
 * GPU drain). A BY_REGION dependency between framebuffer-space stages whose
 * only writes are attachment writes and whose reads are tile-buffer reads
 * (input attachments are LD_TILE, see
 * panvk_vX_nir_lower_input_attachment_loads.c) only needs fragments of later
 * draws to wait for fragments of earlier draws in the same tile. That is what
 * the DCD primitive barrier does; CSF PanVK implements every in-pass
 * BY_REGION barrier that way (csf cmd_fb_barrier). On v9 JM the full-screen
 * draw is a FULLSCREEN job in the vertex/tiler chain.
 */
#define PANVK_FB_STAGES                                                        \
   (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |                                  \
    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |                             \
    VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |                              \
    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT)

#define PANVK_TILE_WRITES                                                      \
   (VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |                                   \
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)

#define PANVK_TILE_ACCESSES                                                    \
   (PANVK_TILE_WRITES | VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT |                \
    VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |                                    \
    VK_ACCESS_2_COLOR_ATTACHMENT_READ_NONCOHERENT_BIT_EXT |                    \
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT)

#define PANVK_COLOR_TILE_ACCESSES                                              \
   (VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |                                   \
    VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |                                    \
    VK_ACCESS_2_COLOR_ATTACHMENT_READ_NONCOHERENT_BIT_EXT |                    \
    VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT)

#define PANVK_ZS_TILE_ACCESSES                                                 \
   (VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |                           \
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |                            \
    VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT)

/* Aspects whose tile-buffer accesses a tile-local dependency orders. Image
 * barriers name them; for global memory barriers they follow from the
 * accesses (an input attachment read may be colour or depth/stencil). */
static VkImageAspectFlags
dep_roa_aspects(VkPipelineStageFlags2 src_stages, VkAccessFlags2 src_access,
                VkPipelineStageFlags2 dst_stages, VkAccessFlags2 dst_access,
                VkImageAspectFlags image_aspects)
{
   if (image_aspects)
      return image_aspects & (VK_IMAGE_ASPECT_COLOR_BIT |
                              VK_IMAGE_ASPECT_DEPTH_BIT |
                              VK_IMAGE_ASPECT_STENCIL_BIT);

   src_stages = vk_expand_src_stage_flags2(src_stages);
   dst_stages = vk_expand_dst_stage_flags2(dst_stages);
   VkAccessFlags2 access = vk_filter_src_access_flags2(src_stages, src_access) |
                           vk_filter_dst_access_flags2(dst_stages, dst_access);
   VkImageAspectFlags aspects = 0;

   if (access & PANVK_COLOR_TILE_ACCESSES)
      aspects |= VK_IMAGE_ASPECT_COLOR_BIT;
   if (access & PANVK_ZS_TILE_ACCESSES)
      aspects |= VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;

   return aspects;
}

static bool
dep_is_tile_local(VkPipelineStageFlags2 src_stages,
                  VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stages,
                  VkAccessFlags2 dst_access)
{
   src_stages = vk_expand_src_stage_flags2(src_stages);
   dst_stages = vk_expand_dst_stage_flags2(dst_stages);

   /* TOP_OF_PIPE as a source and BOTTOM_OF_PIPE as a destination are empty
    * scopes. */
   src_stages &= ~VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
   dst_stages &= ~VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;

   if ((src_stages | dst_stages) & ~PANVK_FB_STAGES)
      return false;

   VkAccessFlags2 src_writes =
      vk_filter_src_access_flags2(src_stages, src_access);
   VkAccessFlags2 dst = vk_filter_dst_access_flags2(dst_stages, dst_access);

   /* Only writes into the tile buffer can be made visible in the tile. */
   if (src_writes & ~PANVK_TILE_WRITES)
      return false;

   /* Writes in the tile buffer are only visible to tile-buffer accesses; a
    * sampled or storage read of an attachment reads memory. */
   if (src_writes && (dst & ~PANVK_TILE_ACCESSES))
      return false;

   return true;
}

static bool
barrier_is_tile_local(const VkDependencyInfo *info,
                      VkImageAspectFlags *roa_aspects)
{
   *roa_aspects = 0;

   if (!(info->dependencyFlags & VK_DEPENDENCY_BY_REGION_BIT))
      return false;

   if (info->bufferMemoryBarrierCount)
      return false;

   for (uint32_t i = 0; i < info->memoryBarrierCount; i++) {
      const VkMemoryBarrier2 *b = &info->pMemoryBarriers[i];

      if (!dep_is_tile_local(b->srcStageMask, b->srcAccessMask,
                             b->dstStageMask, b->dstAccessMask))
         return false;

      *roa_aspects |= dep_roa_aspects(b->srcStageMask, b->srcAccessMask,
                                      b->dstStageMask, b->dstAccessMask, 0);
   }

   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; i++) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];

      if (b->oldLayout != b->newLayout ||
          b->srcQueueFamilyIndex != b->dstQueueFamilyIndex)
         return false;

      if (!dep_is_tile_local(b->srcStageMask, b->srcAccessMask,
                             b->dstStageMask, b->dstAccessMask))
         return false;

      *roa_aspects |= dep_roa_aspects(
         b->srcStageMask, b->srcAccessMask, b->dstStageMask, b->dstAccessMask,
         b->subresourceRange.aspectMask);
   }

   return true;
}

/* LOCAL (RP4-3): a tile-local in-pass barrier without any GPU command.
 *
 * The full-screen primitive barrier of cmd_fb_barrier() lands in every tile
 * of the framebuffer, so every tile of a pass with such a barrier gets its
 * attachments preloaded (the preload runs where a tile has primitives) and
 * written back, and the dummy primitive is rasterized over the whole target
 * once per barrier. On the GT4 barrier road that turned 76 small 640x448
 * passes per frame into full-target load + store passes.
 *
 * The ordering the barrier asks for (fragments of later draws see the
 * attachment writes of earlier fragments at the same pixel) is the
 * ordering rasterization-order attachment access gives: tile-buffer reads
 * (LD_TILE, used for every input attachment that is an attachment of the
 * pass), blending and the ZS tests are ordered per pixel by the hardware,
 * provided no later fragment may forward-pixel-kill an earlier one and ZS
 * tile-buffer reads are not optimised. So the draws recorded after the
 * barrier are packed as rasterization-order draws for the barrier's aspects
 * (FPK off for colour, ZS_TILEBUF_READ_NO_OPT for depth/stencil), until the
 * end of the pass. PANVK_DEBUG=fb_barrier_prim restores the primitive
 * barrier, no_fb_barrier the batch split. */
static void
cmd_fb_barrier_roa(struct panvk_cmd_buffer *cmdbuf,
                   VkImageAspectFlags aspects)
{
   /* Nothing was tiled in this batch yet: earlier batches complete before
    * this batch's fragment job runs, so there is nothing to order. */
   if (!cmdbuf->cur_batch->vtc_jc.first_tiler)
      return;

   cmdbuf->state.gfx.render.fb_barrier_roa |= aspects;
}

/* Emit a full-screen primitive barrier in every enabled layer of the current
 * batch. Returns false if nothing was emitted and the caller must split the
 * batch instead. */
static bool
cmd_fb_barrier(struct panvk_cmd_buffer *cmdbuf)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   const struct panvk_rendering_state *render = &cmdbuf->state.gfx.render;

   /* Nothing was tiled in this batch yet: earlier batches complete before
    * this batch's fragment job runs, so there is nothing to order. */
   if (!batch->vtc_jc.first_tiler)
      return true;

   if (!batch->fb.desc.gpu || !batch->tiler.ctx_descs.gpu)
      return false;

   uint32_t view_mask = render->view_mask;
   uint32_t layer_count =
      view_mask ? util_bitcount(view_mask) : render->layer_count;

   /* Same job index budget as a draw (see prepare_draw). */
   if (batch->vtc_jc.job_index + (4 * layer_count) >= UINT16_MAX)
      return false;

   struct pan_ptr zsd = panvk_cmd_alloc_desc(cmdbuf, DEPTH_STENCIL);
   struct pan_ptr dcd = panvk_cmd_alloc_desc(cmdbuf, DRAW);
   if (!zsd.gpu || !dcd.gpu)
      return false;

   pan_cast_and_pack(zsd.cpu, DEPTH_STENCIL, cfg) {
      cfg.stencil_test_enable = false;
      cfg.depth_write_enable = false;
      cfg.depth_function = MALI_FUNC_ALWAYS;
   }

   pan_cast_and_pack(dcd.cpu, DRAW, cfg) {
      cfg.flags_0.allow_forward_pixel_to_kill = false;
      cfg.flags_0.allow_forward_pixel_to_be_killed = false;
      cfg.flags_0.primitive_barrier = true;
      cfg.flags_0.occlusion_query = MALI_OCCLUSION_MODE_DISABLED;
      cfg.flags_1.sample_mask = 0xFFFF;
      cfg.flags_1.render_target_mask = 0;
      cfg.depth_stencil = zsd.gpu;
   }

   const struct pan_fb_layout *fb = &render->fb.layout;
   struct mali_scissor_packed scissor;
   pan_pack(&scissor, SCISSOR, cfg) {
      cfg.scissor_minimum_x = 0;
      cfg.scissor_minimum_y = 0;
      cfg.scissor_maximum_x = MAX2(fb->width_px, 1) - 1;
      cfg.scissor_maximum_y = MAX2(fb->height_px, 1) - 1;
   }

   for (uint32_t i = 0; i < layer_count; i++) {
      uint32_t layer = view_mask ? u_bit_scan(&view_mask) : i;
      struct pan_ptr job = panvk_cmd_alloc_desc(cmdbuf, FULLSCREEN_JOB);
      if (!job.gpu)
         return false;

      memset(job.cpu, 0, pan_size(FULLSCREEN_JOB));

      pan_section_pack(job.cpu, FULLSCREEN_JOB, PRIMITIVE, cfg) {
         cfg.scissor_array_enable = false;
      }
      pan_section_pack(job.cpu, FULLSCREEN_JOB, DCD, cfg) {
         cfg.address = dcd.gpu;
      }
      pan_section_pack(job.cpu, FULLSCREEN_JOB, TILER, cfg) {
         cfg.address =
            batch->tiler.ctx_descs.gpu + (pan_size(TILER_CONTEXT) * layer);
      }
      memcpy(pan_section_ptr(job.cpu, FULLSCREEN_JOB, SCISSOR), &scissor,
             pan_size(SCISSOR));

      pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_FULLSCREEN, false, false, 0,
                     0, &job, false);
      util_dynarray_append(&batch->jobs, job.cpu);
   }

   return true;
}
#endif

/* LOCAL (Valkyrie V4): does a dependency order work that may run in the
 * fragment job chain before vertex/tiler work of a batch that also has a
 * fragment job? Only then must the next batch's vertex/tiler chain wait for
 * the fragment jobs submitted before it (see panvk_queue_submit_batch).
 *
 * Source side: stages that only ever run in vertex/tiler chains need no wait,
 * those chains run in submission order. Destination side: fragment stages
 * run in the fragment job, which runs after earlier fragment jobs (one job
 * slot, in order). Compute dispatches always get a batch of their own with no
 * fragment job, whose chain always waits for earlier fragment work, and so do
 * the vk_meta transfer operations done with compute; the graphics ones only
 * read host-written data in their vertex/tiler chain. So compute and transfer
 * destinations are covered too (ALL_TRANSFER expands to acceleration
 * structure copies as well, which PanVK does not have). What is left
 * (indirect, index and vertex input, the pre-rasterization shaders,
 * ALL_COMMANDS, anything else) waits. */
#define PANVK_VTC_ONLY_STAGES                                                  \
   (VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |                                      \
    VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |                                    \
    VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |                                     \
    VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |                                      \
    VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |                           \
    VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |                                    \
    VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |                      \
    VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |                   \
    VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |                                  \
    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |                                   \
    VK_PIPELINE_STAGE_2_HOST_BIT)

#define PANVK_FRAG_CHAIN_DST_STAGES                                            \
   (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |                                  \
    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |                             \
    VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |                              \
    VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |                          \
    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |                                   \
    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT |                                     \
    VK_PIPELINE_STAGE_2_COPY_BIT |                                             \
    VK_PIPELINE_STAGE_2_RESOLVE_BIT |                                          \
    VK_PIPELINE_STAGE_2_BLIT_BIT |                                             \
    VK_PIPELINE_STAGE_2_CLEAR_BIT |                                            \
    VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR |                  \
    VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT |                                   \
    VK_PIPELINE_STAGE_2_HOST_BIT)

static bool
dep_needs_frag_to_vtc_wait(VkPipelineStageFlags2 src_stages,
                           VkPipelineStageFlags2 dst_stages)
{
   src_stages = vk_expand_src_stage_flags2(src_stages);
   dst_stages = vk_expand_dst_stage_flags2(dst_stages);

   return (src_stages & ~PANVK_VTC_ONLY_STAGES) &&
          (dst_stages & ~PANVK_FRAG_CHAIN_DST_STAGES);
}

/* LOCAL (Valkyrie, valkyrie-perf): a dependency that dep_needs_frag_to_vtc_wait()
 * flags can often wait lazily. When the only stages it orders in the
 * vertex/tiler chain are the pre-rasterization shaders, and the only writes it
 * makes visible are attachment writes, the chain only has to wait for the
 * earlier fragment jobs if one of its shaders can read memory through a
 * descriptor (textures, images, storage) or writes memory (WAR). Vertex
 * input, index and indirect reads, and other writers (shader storage, transfer,
 * host) keep the immediate wait. Cemu emits one such barrier between almost
 * every pair of render passes (colour/depth output -> VS|GS|FS), and its vertex
 * shaders only read vertex attributes and uniforms.
 *
 * Buffer and image barriers qualify like memory barriers only without a
 * layout change or queue family transfer. */
#define PANVK_PRERAST_SHADER_STAGES                                            \
   (VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |                                    \
    VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |                      \
    VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |                   \
    VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT)

#define PANVK_LAZY_SRC_ACCESS                                                  \
   (VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT |      \
    VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT |    \
    VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT |     \
    VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |                                    \
    VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |                                   \
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |                            \
    VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |                           \
    VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_HOST_READ_BIT |               \
    VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |       \
    VK_ACCESS_2_SHADER_STORAGE_READ_BIT)

enum panvk_frag_dep_kind {
   PANVK_FRAG_DEP_NONE,
   PANVK_FRAG_DEP_LAZY,
   PANVK_FRAG_DEP_NOW,
};

static enum panvk_frag_dep_kind
dep_frag_to_vtc_kind(VkPipelineStageFlags2 src_stages,
                     VkAccessFlags2 src_access,
                     VkPipelineStageFlags2 dst_stages, bool transition)
{
   if (!dep_needs_frag_to_vtc_wait(src_stages, dst_stages))
      return PANVK_FRAG_DEP_NONE;

   dst_stages = vk_expand_dst_stage_flags2(dst_stages);
   if (transition || PANVK_DEBUG(NO_LAZY_VS_DEP) ||
       (dst_stages &
        ~(PANVK_FRAG_CHAIN_DST_STAGES | PANVK_PRERAST_SHADER_STAGES)) ||
       (src_access & ~PANVK_LAZY_SRC_ACCESS))
      return PANVK_FRAG_DEP_NOW;

   return PANVK_FRAG_DEP_LAZY;
}

static enum panvk_frag_dep_kind
barrier_frag_to_vtc_kind(const VkDependencyInfo *info)
{
   enum panvk_frag_dep_kind kind = PANVK_FRAG_DEP_NONE;

   for (uint32_t i = 0; i < info->memoryBarrierCount; i++) {
      const VkMemoryBarrier2 *b = &info->pMemoryBarriers[i];
      kind = MAX2(kind, dep_frag_to_vtc_kind(b->srcStageMask, b->srcAccessMask,
                                             b->dstStageMask, false));
   }

   for (uint32_t i = 0; i < info->bufferMemoryBarrierCount; i++) {
      const VkBufferMemoryBarrier2 *b = &info->pBufferMemoryBarriers[i];
      kind = MAX2(kind, dep_frag_to_vtc_kind(
                           b->srcStageMask, b->srcAccessMask, b->dstStageMask,
                           b->srcQueueFamilyIndex != b->dstQueueFamilyIndex));
   }

   for (uint32_t i = 0; i < info->imageMemoryBarrierCount; i++) {
      const VkImageMemoryBarrier2 *b = &info->pImageMemoryBarriers[i];
      kind = MAX2(kind, dep_frag_to_vtc_kind(
                           b->srcStageMask, b->srcAccessMask, b->dstStageMask,
                           b->oldLayout != b->newLayout ||
                              b->srcQueueFamilyIndex !=
                                 b->dstQueueFamilyIndex));
   }

   return kind;
}

#if PAN_ARCH == 9
/* LOCAL (Valkyrie, valkyrie-perf2): can a barrier between two render passes
 * stay inside a merged batch (see state.jm_merge)? Only global memory
 * barriers from attachment accesses to the stages of a draw qualify: tile
 * order keeps attachment accesses of later draws after earlier ones, and
 * jm_merge_draw_hazard() catches shader reads of written attachments. */
static bool
jm_merge_barrier_ok(const VkDependencyInfo *info)
{
   if (info->bufferMemoryBarrierCount || info->imageMemoryBarrierCount ||
       barrier_frag_to_vtc_kind(info) == PANVK_FRAG_DEP_NOW)
      return false;

   for (uint32_t i = 0; i < info->memoryBarrierCount; i++) {
      const VkMemoryBarrier2 *b = &info->pMemoryBarriers[i];
      VkPipelineStageFlags2 src = vk_expand_src_stage_flags2(b->srcStageMask);
      VkPipelineStageFlags2 dst = vk_expand_dst_stage_flags2(b->dstStageMask);

      if (src & ~(VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
                  VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                  VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                  VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT))
         return false;

      if (b->srcAccessMask &
          ~(VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT))
         return false;

      if (dst & ~(PANVK_PRERAST_SHADER_STAGES |
                  VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                  VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                  VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
                  VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                  VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT))
         return false;
   }

   return true;
}

/* LOCAL (Valkyrie, valkyrie-perf2): buffer copies inside a batch left open
 * for a render-pass merge (see CmdCopyMemoryKHR). Before the copy: barriers
 * into transfer stages that make no shader or attachment writes visible (the
 * copy waits for the batch's earlier jobs and all earlier work, and does not
 * write what the batch's fragment shaders read). After it: barriers from
 * transfer stages (later jobs of the batch start after the copy, its
 * fragment job after the whole chain). No image barriers either way. */
#define JM_TRANSFER_STAGES                                                     \
   (VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT |     \
    VK_PIPELINE_STAGE_2_BLIT_BIT | VK_PIPELINE_STAGE_2_RESOLVE_BIT |          \
    VK_PIPELINE_STAGE_2_CLEAR_BIT |                                            \
    VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR)

static bool
jm_copy_barrier_ok(const VkDependencyInfo *info, bool before)
{
   if (info->imageMemoryBarrierCount)
      return false;

   for (uint32_t i = 0;
        i < info->memoryBarrierCount + info->bufferMemoryBarrierCount; i++) {
      VkPipelineStageFlags2 src_stages, dst_stages;
      VkAccessFlags2 src_access;

      if (i < info->memoryBarrierCount) {
         const VkMemoryBarrier2 *b = &info->pMemoryBarriers[i];
         src_stages = b->srcStageMask;
         dst_stages = b->dstStageMask;
         src_access = b->srcAccessMask;
      } else {
         const VkBufferMemoryBarrier2 *b =
            &info->pBufferMemoryBarriers[i - info->memoryBarrierCount];
         if (b->srcQueueFamilyIndex != b->dstQueueFamilyIndex)
            return false;
         src_stages = b->srcStageMask;
         dst_stages = b->dstStageMask;
         src_access = b->srcAccessMask;
      }

      src_stages = vk_expand_src_stage_flags2(src_stages);
      dst_stages = vk_expand_dst_stage_flags2(dst_stages);

      if (before) {
         if (dst_stages & ~(JM_TRANSFER_STAGES |
                            VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT))
            return false;
         if (src_access & ~(VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                            VK_ACCESS_2_INDEX_READ_BIT |
                            VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
                            VK_ACCESS_2_UNIFORM_READ_BIT |
                            VK_ACCESS_2_SHADER_READ_BIT |
                            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                            VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                            VK_ACCESS_2_TRANSFER_READ_BIT |
                            VK_ACCESS_2_TRANSFER_WRITE_BIT |
                            VK_ACCESS_2_HOST_READ_BIT |
                            VK_ACCESS_2_HOST_WRITE_BIT |
                            VK_ACCESS_2_MEMORY_READ_BIT))
            return false;
      } else {
         if (src_stages & ~(JM_TRANSFER_STAGES |
                            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT))
            return false;
      }
   }

   return true;
}
#endif

#if PAN_ARCH == 9
static bool
jm_ranges_overlap(uint64_t lo0, uint64_t hi0, uint64_t lo1, uint64_t hi1)
{
   return lo0 < hi1 && lo1 < hi0;
}

void
panvk_per_arch(cmd_jm_copy_merge_begin)(struct panvk_cmd_buffer *cmdbuf,
                                        const VkCopyDeviceMemoryInfoKHR *info)
{
   struct panvk_cmd_buffer_jm_merge_state *m = &cmdbuf->state.jm_merge;
   const struct panvk_rendering_state *render = &cmdbuf->state.gfx.render;

   m->copy_append = false;
   if (PANVK_DEBUG(NO_COPY_MERGE) || !m->open)
      return;
   if (!m->copy_window || !cmdbuf->cur_batch || info->regionCount > 8) {
      VALK_STAT_ADD(copy_merge_no_window, 1);
      return;
   }
   if (m->fs_unknown) {
      VALK_STAT_ADD(copy_merge_fs_unknown, 1);
      return;
   }

   /* Attachments of the open pass: their memory is written when the
    * fragment job runs, after the copy. */
   const struct panvk_image_view *atts[MAX_RTS + 2];
   unsigned natt = 0;
   for (unsigned i = 0; i < MAX_RTS; i++) {
      if (render->color_attachments.iviews[i])
         atts[natt++] = render->color_attachments.iviews[i];
   }
   if (render->z_attachment.iview)
      atts[natt++] = render->z_attachment.iview;
   if (render->s_attachment.iview)
      atts[natt++] = render->s_attachment.iview;

   for (uint32_t r = 0; r < info->regionCount; r++) {
      const VkDeviceMemoryCopyKHR *c = &info->pRegions[r];
      uint64_t lo = c->dstRange.address, hi = lo + c->dstRange.size;
      uint64_t slo = c->srcRange.address, shi = slo + c->srcRange.size;

      for (unsigned i = 0; i < m->fs_range_count; i++) {
         if (jm_ranges_overlap(lo, hi, m->fs_ranges[i].lo, m->fs_ranges[i].hi))
            return;
      }

      for (unsigned i = 0; i < natt; i++) {
         const struct panvk_image *img =
            container_of(atts[i]->vk.image, struct panvk_image, vk);
         for (unsigned p = 0; p < img->plane_count; p++) {
            const struct panvk_device_memory *mem = img->planes[p].mem;
            if (!mem ||
                jm_ranges_overlap(lo, hi, mem->addr.dev,
                                  mem->addr.dev + mem->vk.size) ||
                jm_ranges_overlap(slo, shi, mem->addr.dev,
                                  mem->addr.dev + mem->vk.size))
               return;
         }
      }
   }

   m->copy_append = true;
}

void
panvk_per_arch(cmd_jm_copy_merge_end)(struct panvk_cmd_buffer *cmdbuf)
{
   struct panvk_cmd_buffer_jm_merge_state *m = &cmdbuf->state.jm_merge;

   if (m->copy_append && m->open && cmdbuf->cur_batch) {
      m->copy_done = true;
      VALK_STAT_ADD(copy_merges, 1);
   }
   m->copy_append = false;
}
#endif

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdPipelineBarrier2)(VkCommandBuffer commandBuffer,
                                    const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

#if PAN_ARCH == 9
   /* LOCAL (Valkyrie, RP4-93): a barrier ends a run of tessellation draws
    * (no compute stage moves before work it may depend on). */
   if (cmdbuf->cur_batch)
      cmdbuf->cur_batch->jm_tess_run = false;
   /* LOCAL (Valkyrie, valkyrie-perf2): between two passes that may merge. */
   if (cmdbuf->state.jm_merge.open && !PANVK_DEBUG(NO_COPY_MERGE)) {
      bool after = cmdbuf->state.jm_merge.copy_done &&
                   jm_copy_barrier_ok(pDependencyInfo, false);
      if (!after && jm_copy_barrier_ok(pDependencyInfo, true)) {
         cmdbuf->state.jm_merge.copy_window = true;
         VALK_STAT_ADD(barriers, 1);
         return;
      }
      if (after) {
         /* What it asks of later batches still applies to them. */
         VALK_STAT_ADD(barriers, 1);
         if (barrier_frag_to_vtc_kind(pDependencyInfo) == PANVK_FRAG_DEP_NOW)
            panvk_cmd_jm_add_frag_dep(cmdbuf);
         return;
      }
   }
   if (cmdbuf->state.jm_merge.open) {
      if (jm_merge_barrier_ok(pDependencyInfo)) {
         VALK_STAT_ADD(barriers, 1);
         if (barrier_frag_to_vtc_kind(pDependencyInfo) ==
             PANVK_FRAG_DEP_LAZY) {
            VALK_STAT_ADD(dep_lazy, 1);
            cmdbuf->state.jm_vs_frag_dep = true;
         }
         return;
      }
      panvk_per_arch(cmd_close_batch)(cmdbuf);
   }
#endif

#if PAN_ARCH == 9
   VkImageAspectFlags roa_aspects;
   if (cmdbuf->cur_batch && cmdbuf->state.gfx.render.in_render_pass &&
       !PANVK_DEBUG(NO_FB_BARRIER) &&
       barrier_is_tile_local(pDependencyInfo, &roa_aspects)) {
      if (!PANVK_DEBUG(FB_BARRIER_PRIM)) {
         cmd_fb_barrier_roa(cmdbuf, roa_aspects);
         return;
      }
      if (cmd_fb_barrier(cmdbuf))
         return;
   }
#endif

#if PAN_ARCH == 9
   /* LOCAL (Valkyrie, valkyrie-perf2): after a dispatch whose batch may be
    * continued by the next render pass (state.jm_compute_open), a barrier
    * without image barriers keeps the batch open: jobs added later to its
    * chain start after a NULL barrier job (see CmdBeginRendering), its
    * fragment job after the whole chain. Image barriers close it. */
   if (cmdbuf->state.jm_compute_open &&
       pDependencyInfo->imageMemoryBarrierCount)
      panvk_per_arch(cmd_close_batch)(cmdbuf);
   bool keep_batch = cmdbuf->state.jm_compute_open;
#else
   bool keep_batch = false;
#endif

   VALK_STAT_ADD(barriers, 1);
   switch (barrier_frag_to_vtc_kind(pDependencyInfo)) {
   case PANVK_FRAG_DEP_NOW:
      VALK_STAT_ADD(dep_now, 1);
      panvk_cmd_jm_add_frag_dep(cmdbuf);
      break;
   case PANVK_FRAG_DEP_LAZY:
      VALK_STAT_ADD(dep_lazy, 1);
      cmdbuf->state.jm_vs_frag_dep = true;
      break;
   default:
      break;
   }
   /* Caches are flushed/invalidated at batch boundaries for now, nothing to do
    * for memory barriers assuming we implement barriers with the creation of a
    * new batch.
    * FIXME: We can probably do better with a CacheFlush job that has the
    * barrier flag set to true.
    */
   if (cmdbuf->cur_batch && !keep_batch) {
      if (cmdbuf->state.gfx.render.in_render_pass)
         VALK_STAT_ADD(barrier_rp_splits, 1);
      panvk_per_arch(cmd_close_batch)(cmdbuf);
      panvk_per_arch(cmd_open_batch)(cmdbuf);
   }
}

/* LOCAL (Valkyrie, RP4-72): the command pool keeps the big BOs of its
 * command buffers' TLS pools (compute shared memory, WLS, of every batch
 * that uses it, and thread storage when the per-device shared TLS is not
 * used) on a free list for reuse, and upstream frees that list only when
 * the pool is destroyed or reset with RELEASE_RESOURCES. Any BO big enough
 * serves a request, so a small request can take a big BO and the next big
 * one makes another: the list grows without bound in apps that record many
 * compute batches (the MK8 thread storage growth, RP4-78, for WLS). Keep at
 * most this many bytes of them when a command buffer gives its BOs back. */
#define PANVK_TLS_BIG_BO_POOL_MAX_BYTES (64ull * 1024 * 1024)

static void
jm_trim_tls_big_bos(struct panvk_cmd_buffer *cmdbuf)
{
   struct panvk_cmd_pool *pool =
      container_of(cmdbuf->vk.pool, struct panvk_cmd_pool, vk);

   panvk_bo_pool_trim(&pool->tls_big_bo_pool,
                      PANVK_TLS_BIG_BO_POOL_MAX_BYTES);
}

static void
panvk_reset_cmdbuf(struct vk_command_buffer *vk_cmdbuf,
                   VkCommandBufferResetFlags flags)
{
   struct panvk_cmd_buffer *cmdbuf =
      container_of(vk_cmdbuf, struct panvk_cmd_buffer, vk);

#if PAN_ARCH == 9
   panvk_per_arch(cmd_jm_tess_feedback)(cmdbuf);
#endif
   vk_command_buffer_reset(&cmdbuf->vk);

   list_for_each_entry_safe(struct panvk_batch, batch, &cmdbuf->batches, node) {
      list_del(&batch->node);
      util_dynarray_fini(&batch->jobs);
      util_dynarray_fini(&batch->event_ops);
      util_dynarray_fini(&batch->job_tmpl_blob);
      util_dynarray_fini(&batch->job_tmpl_sizes);

      vk_free(&cmdbuf->vk.pool->alloc, batch);
   }

   panvk_pool_reset(&cmdbuf->desc_pool);
   panvk_pool_reset(&cmdbuf->tls_pool);
   jm_trim_tls_big_bos(cmdbuf);
   cmdbuf->shared_tls_mask = 0;
   panvk_pool_reset(&cmdbuf->varying_pool);
   panvk_cmd_buffer_obj_list_reset(cmdbuf, push_sets);

   memset(&cmdbuf->state, 0, sizeof(cmdbuf->state));
}

static void
panvk_destroy_cmdbuf(struct vk_command_buffer *vk_cmdbuf)
{
   struct panvk_cmd_buffer *cmdbuf =
      container_of(vk_cmdbuf, struct panvk_cmd_buffer, vk);
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);

#if PAN_ARCH == 9
   panvk_per_arch(cmd_jm_tess_feedback)(cmdbuf);
   util_dynarray_fini(&cmdbuf->jm_tess_feedback);
#endif

   list_for_each_entry_safe(struct panvk_batch, batch, &cmdbuf->batches, node) {
      list_del(&batch->node);
      util_dynarray_fini(&batch->jobs);
      util_dynarray_fini(&batch->event_ops);
      util_dynarray_fini(&batch->job_tmpl_blob);
      util_dynarray_fini(&batch->job_tmpl_sizes);

      vk_free(&cmdbuf->vk.pool->alloc, batch);
   }

#if PAN_ARCH < 9
   panvk_shader_link_cleanup(&cmdbuf->state.gfx.link);
#endif

   panvk_pool_cleanup(&cmdbuf->desc_pool);
   panvk_pool_cleanup(&cmdbuf->tls_pool);
   jm_trim_tls_big_bos(cmdbuf);
   panvk_pool_cleanup(&cmdbuf->varying_pool);
   panvk_cmd_buffer_obj_list_cleanup(cmdbuf, push_sets);
   vk_command_buffer_finish(&cmdbuf->vk);
   vk_free(&dev->vk.alloc, cmdbuf);
}

static VkResult
panvk_create_cmdbuf(struct vk_command_pool *vk_pool, VkCommandBufferLevel level,
                    struct vk_command_buffer **cmdbuf_out)
{
   struct panvk_device *device =
      container_of(vk_pool->base.device, struct panvk_device, vk);
   struct panvk_cmd_pool *pool =
      container_of(vk_pool, struct panvk_cmd_pool, vk);
   struct panvk_cmd_buffer *cmdbuf;

   cmdbuf = vk_zalloc(&device->vk.alloc, sizeof(*cmdbuf), 8,
                      VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!cmdbuf)
      return panvk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result = vk_command_buffer_init_with_params(
      &cmdbuf->vk,
      &(struct vk_command_buffer_init_params) {
         .pool = &pool->vk,
         .ops = &panvk_per_arch(cmd_buffer_ops),
         .level = level,
         .needs_cmd_queue = level == VK_COMMAND_BUFFER_LEVEL_SECONDARY,
      });
   if (result != VK_SUCCESS) {
      vk_free(&device->vk.alloc, cmdbuf);
      return result;
   }

   panvk_cmd_buffer_obj_list_init(cmdbuf, push_sets);
   cmdbuf->vk.dynamic_graphics_state.vi = &cmdbuf->state.gfx.dynamic.vi;
   cmdbuf->vk.dynamic_graphics_state.ms.sample_locations =
      &cmdbuf->state.gfx.dynamic.sl;

   struct panvk_pool_properties desc_pool_props = {
      .create_flags =
         panvk_device_adjust_bo_flags(device, PAN_KMOD_BO_FLAG_WB_MMAP),
      .slab_size = 64 * 1024,
      .label = "Command buffer descriptor pool",
      .prealloc = true,
      .owns_bos = true,
      .needs_locking = false,
   };
   panvk_pool_init(&cmdbuf->desc_pool, device, &pool->desc_bo_pool, NULL,
                   &desc_pool_props);

   struct panvk_pool_properties tls_pool_props = {
      .create_flags =
         panvk_device_adjust_bo_flags(device, PAN_KMOD_BO_FLAG_NO_MMAP),
      .slab_size = 64 * 1024,
      .label = "TLS pool",
      .prealloc = false,
      .owns_bos = true,
      .needs_locking = false,
   };
   panvk_pool_init(&cmdbuf->tls_pool, device, &pool->tls_bo_pool, &pool->tls_big_bo_pool,
                   &tls_pool_props);

   struct panvk_pool_properties var_pool_props = {
      .create_flags =
         panvk_device_adjust_bo_flags(device, PAN_KMOD_BO_FLAG_NO_MMAP),
      .slab_size = 64 * 1024,
      .label = "Varying pool",
      .prealloc = false,
      .owns_bos = true,
      .needs_locking = false,
   };
   panvk_pool_init(&cmdbuf->varying_pool, device, &pool->varying_bo_pool, NULL,
                   &var_pool_props);

   list_inithead(&cmdbuf->batches);
   *cmdbuf_out = &cmdbuf->vk;
   return VK_SUCCESS;
}

const struct vk_command_buffer_ops panvk_per_arch(cmd_buffer_ops) = {
   .create = panvk_create_cmdbuf,
   .reset = panvk_reset_cmdbuf,
   .destroy = panvk_destroy_cmdbuf,
};

VKAPI_ATTR VkResult VKAPI_CALL
panvk_per_arch(BeginCommandBuffer)(VkCommandBuffer commandBuffer,
                                   const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   vk_command_buffer_begin(&cmdbuf->vk, pBeginInfo);
   /* Work submitted before this command buffer is unknown here. */
   panvk_cmd_jm_add_frag_dep(cmdbuf);
   cmdbuf->state.jm_vs_frag_dep = false;
   memset(&cmdbuf->state.jm_merge, 0, sizeof(cmdbuf->state.jm_merge));
   cmdbuf->state.jm_compute_open = false;
   cmdbuf->one_time_submit =
      pBeginInfo->flags & VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

   return VK_SUCCESS;
}
