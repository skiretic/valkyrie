/*
 * Copyright © 2021 Collabora Ltd.
 *
 * Derived from tu_device.c which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 * Copyright © 2015 Intel Corporation
 *
 * SPDX-License-Identifier: MIT
 */

#include "genxml/gen_macros.h"

#include "decode.h"

#include "panvk_cmd_buffer.h"
#include "panvk_device.h"
#include "panvk_entrypoints.h"
#include "panvk_event.h"
#include "panvk_image.h"
#include "panvk_image_view.h"
#include "panvk_instance.h"
#include "panvk_physical_device.h"
#include "panvk_priv_bo.h"
#include "panvk_queue.h"
#include "panvk_valk_snap.h"

#include "vk_common_entrypoints.h"
#include "vk_drm_syncobj.h"
#include "vk_framebuffer.h"

#include "kmod/pan_kmod.h"

#include "drm-uapi/panfrost_drm.h"

#include "util/bitset.h"
#include "util/libsync.h"
#include "util/os_time.h"

/* LOCAL (Valkyrie, RP4-59): job bits of the rp4pro kernel's panfrost, not in
 * the upstream uAPI header (see panvk_vX_device.c). */
#define PANVK_PANFROST_JD_REQ_SKIP_CACHE_START (1u << 28)
#define PANVK_PANFROST_JD_REQ_SKIP_CACHE_END (1u << 29)

/* Report a job the kernel flagged as failed (fault or scheduler timeout), and
 * stop tracking the jobs once they have all signaled. */
static VkResult
panvk_queue_poll_job_errors_locked(struct panvk_gpu_queue *queue)
{
   simple_mtx_assert_locked(&queue->pending_jobs_lock);

   if (queue->pending_jobs_fd < 0)
      return VK_SUCCESS;

   struct sync_file_info info = {0};
   if (ioctl(queue->pending_jobs_fd, SYNC_IOC_FILE_INFO, &info))
      return vk_queue_set_lost(&queue->vk, "SYNC_IOC_FILE_INFO failed: %m");

   if (info.status < 0) {
      close(queue->pending_jobs_fd);
      queue->pending_jobs_fd = -1;
      return vk_queue_set_lost(&queue->vk, "GPU job failed: %s",
                               strerror(-info.status));
   }

   if (info.status == 1) {
      close(queue->pending_jobs_fd);
      queue->pending_jobs_fd = -1;
   }

   return VK_SUCCESS;
}

static VkResult
panvk_queue_poll_job_errors(struct panvk_gpu_queue *queue)
{
   simple_mtx_lock(&queue->pending_jobs_lock);
   VkResult result = panvk_queue_poll_job_errors_locked(queue);
   simple_mtx_unlock(&queue->pending_jobs_lock);

   return result;
}

/* Add the job we just submitted, whose fence is now in queue->sync, to the
 * set of jobs we check for errors. */
static VkResult
panvk_queue_track_job(struct panvk_gpu_queue *queue)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);

   int fd = -1;
   if (pan_kmod_sync_export_file(dev->kmod.dev, queue->sync, &fd))
      return vk_queue_set_lost(&queue->vk, "sync file export failed: %m");

   simple_mtx_lock(&queue->pending_jobs_lock);

   VkResult result = panvk_queue_poll_job_errors_locked(queue);
   if (result == VK_SUCCESS &&
       sync_accumulate("panvk", &queue->pending_jobs_fd, fd))
      result = vk_queue_set_lost(&queue->vk, "sync file merge failed: %m");

   simple_mtx_unlock(&queue->pending_jobs_lock);
   close(fd);

   return result;
}

static unsigned
panvk_job_desc_size(const uint32_t *w)
{
   switch ((w[4] >> 1) & 0x7f) {
   case MALI_JOB_TYPE_WRITE_VALUE:
      return pan_size(WRITE_VALUE_JOB);
   case MALI_JOB_TYPE_CACHE_FLUSH:
      return pan_size(CACHE_FLUSH_JOB);
   case MALI_JOB_TYPE_COMPUTE:
      return pan_size(COMPUTE_JOB);
   case MALI_JOB_TYPE_TILER:
      return pan_size(TILER_JOB);
   case MALI_JOB_TYPE_FRAGMENT:
      return pan_size(FRAGMENT_JOB);
#if PAN_ARCH >= 9
   case MALI_JOB_TYPE_MALLOC_VERTEX:
      return pan_size(MALLOC_VERTEX_JOB);
   case MALI_JOB_TYPE_FULLSCREEN:
      return pan_size(FULLSCREEN_JOB);
#else
   case MALI_JOB_TYPE_INDEXED_VERTEX:
      return pan_size(INDEXED_VERTEX_JOB);
#endif
   default:
      return pan_size(JOB_HEADER);
   }
}

#if PAN_ARCH == 9
/* LOCAL (Valkyrie, RP4-96 debug): with PANVK_DEBUG=sync, each job chain is
 * waited for right after its submit. Walk its job headers; at the first one
 * that is not COMPLETE, print the job, decode both chains of the batch
 * (descriptors, shaders with disassembly) into PANDECODE_DUMP_FILE, then
 * abort, as pandecode_abort_on_fault() did, but leaving the decode behind.
 * Debug only: nothing changes unless PANVK_DEBUG=sync. */
struct valk_snapset {
   unsigned n, njobs;
   bool bad_at_submit;
   struct {
      uint64_t va;
      size_t len;
      uint8_t *data;
   } r[16];
   uint64_t jobs[512];
};

static bool
valk_job_type_ok(unsigned t)
{
   return t == 1 || t == 2 || t == 3 || t == 4 || t == 7 || t == 9 ||
          t == 10 || t == 11 || t == 12;
}

/* LOCAL (RP4-96 debug): with PANVK_DEBUG=sync, copy the memory that holds a
 * chain's jobs right before PANFROST_SUBMIT, so a fault can be diffed against
 * what the CPU had written by submit time. Also checks every job header now:
 * a bad header at submit means the corruption happened before the GPU ran. */
static struct valk_snapset *
valk_snap_take(struct panvk_device *dev, struct panvk_cmd_buffer *cmdbuf,
               uint64_t jc, unsigned is_frag)
{
   struct pandecode_context *ctx = dev->debug.decode_ctx;
   struct valk_snapset *ss = calloc(1, sizeof(*ss));
   uint64_t va = jc;

   valk_ev_log(VEV_SUBMIT, jc, 0, cmdbuf ? (void *)&cmdbuf->desc_pool : NULL,
               is_frag, NULL);
   static unsigned valk_submits;
   if (!(p_atomic_inc_return(&valk_submits) % 64))
      valk_mapcheck("periodic");
   if (!ss)
      return NULL;

   simple_mtx_lock(&ctx->lock);
   while (va && ss->njobs < ARRAY_SIZE(ss->jobs)) {
      uint64_t mva;
      size_t mlen;
      const uint8_t *base = valk_snap_lookup(ctx, va, &mva, &mlen);
      if (!base) {
         fprintf(stderr, "valk-snap: SUBMIT-TIME job 0x%" PRIx64
                 " is not in any host-mapped BO (chain 0x%" PRIx64 ")\n", va, jc);
         ss->bad_at_submit = true;
         break;
      }

      uint64_t rva = mva;
      size_t rlen = mlen;
      if (mlen > (1u << 20)) {
         rva = MAX2(mva, (va & ~0xfffull) - 0x8000);
         rlen = MIN2(0x10000, mva + mlen - rva);
      }
      bool have = false;
      for (unsigned i = 0; i < ss->n; i++)
         have |= ss->r[i].va <= va && va + 128 <= ss->r[i].va + ss->r[i].len;
      if (!have && ss->n < ARRAY_SIZE(ss->r)) {
         ss->r[ss->n].data = malloc(rlen);
         if (ss->r[ss->n].data) {
            memcpy(ss->r[ss->n].data, base + (rva - mva), rlen);
            ss->r[ss->n].va = rva;
            ss->r[ss->n].len = rlen;
            ss->n++;
         }
      }

      const uint8_t *hp = base + (va - mva);
      pan_unpack((const struct mali_job_header_packed *)hp, JOB_HEADER, h);
      ss->jobs[ss->njobs++] = va;

      uint64_t nva;
      size_t nlen;
      if (!valk_job_type_ok(h.type) ||
          (h.next && !valk_snap_lookup(ctx, h.next, &nva, &nlen))) {
         fprintf(stderr, "valk-snap: SUBMIT-TIME bad job header in %s chain 0x%"
                 PRIx64 " job #%u at 0x%" PRIx64 ": type %u next 0x%" PRIx64 "\n",
                 is_frag ? "frag" : "vtc", jc, ss->njobs - 1, va,
                 (unsigned)h.type, h.next);
         valk_snap_hexdump("submit", va, hp, 128);
         ss->bad_at_submit = true;
         simple_mtx_unlock(&ctx->lock);
         valk_ev_report(va, 128);
         simple_mtx_lock(&ctx->lock);
         break;
      }
      va = h.next;
   }
   simple_mtx_unlock(&ctx->lock);
   return ss;
}

static void
valk_snap_free(struct valk_snapset *ss)
{
   if (!ss)
      return;
   for (unsigned i = 0; i < ss->n; i++)
      free(ss->r[i].data);
   free(ss);
}

static bool
valk_snap_gpu_written(const struct valk_snapset *ss, uint64_t va)
{
   /* Words 0-3 of a job header (status, first task, fault pointer) are
    * written by the GPU. */
   for (unsigned i = 0; i < ss->njobs; i++) {
      if (va >= ss->jobs[i] && va < ss->jobs[i] + 16)
         return true;
   }
   return false;
}

/* Caller holds ctx->lock; memory was invalidated after the wait. */
static void
valk_snap_diff(struct pandecode_context *ctx, const struct valk_snapset *ss,
               uint64_t fva)
{
   unsigned lines = 0, shown = 0;
   uint64_t first_lines[4];
   unsigned nfirst = 0;

   fprintf(stderr, "valk-snap: fault at 0x%" PRIx64 ", %u jobs and %u ranges "
           "snapshotted at submit, bad_at_submit %d\n",
           fva, ss->njobs, ss->n, ss->bad_at_submit);

   for (unsigned i = 0; i < ss->n; i++) {
      uint64_t mva;
      size_t mlen;
      const uint8_t *base = valk_snap_lookup(ctx, ss->r[i].va, &mva, &mlen);
      if (!base || ss->r[i].va + ss->r[i].len > mva + mlen) {
         fprintf(stderr, "valk-diff: range 0x%" PRIx64 "+0x%zx no longer mapped\n",
                 ss->r[i].va, ss->r[i].len);
         continue;
      }
      const uint8_t *cur = base + (ss->r[i].va - mva);
      for (size_t off = 0; off < ss->r[i].len; off += 64) {
         size_t l = MIN2(64, ss->r[i].len - off);
         unsigned nb = 0;
         for (size_t b = 0; b < l; b++) {
            if (cur[off + b] != ss->r[i].data[off + b] &&
                !valk_snap_gpu_written(ss, ss->r[i].va + off + b))
               nb++;
         }
         if (!nb)
            continue;
         uint64_t lva = ss->r[i].va + off;
         lines++;
         if (nfirst < ARRAY_SIZE(first_lines))
            first_lines[nfirst++] = lva;
         if (shown++ < 32)
            fprintf(stderr, "valk-diff: line 0x%" PRIx64 " %u bytes changed after submit\n",
                    lva, nb);
         if (shown <= 6) {
            valk_snap_hexdump("snap", lva, ss->r[i].data + off, l);
            valk_snap_hexdump("now ", lva, cur + off, l);
         }
      }
   }
   fprintf(stderr, "valk-diff: %u changed 64-byte lines in the snapshotted ranges\n",
           lines);

   /* The faulting header: as snapshotted and as it is now. */
   for (unsigned i = 0; i < ss->n; i++) {
      if (fva >= ss->r[i].va && fva + 128 <= ss->r[i].va + ss->r[i].len) {
         const uint8_t *sp = ss->r[i].data + (fva - ss->r[i].va);
         pan_unpack((const struct mali_job_header_packed *)sp, JOB_HEADER, sh);
         fprintf(stderr, "valk-snap: faulting header AT SUBMIT: type %u index %u "
                 "next 0x%" PRIx64 " (%s)\n", (unsigned)sh.type, sh.index, sh.next,
                 valk_job_type_ok(sh.type) ? "valid" : "INVALID");
         valk_snap_hexdump("hdr-snap", fva, sp, 128);
      }
   }
   uint64_t mva;
   size_t mlen;
   const uint8_t *base = valk_snap_lookup(ctx, fva, &mva, &mlen);
   if (base && fva + 128 <= mva + mlen) {
      const uint8_t *cp = base + (fva - mva);
      valk_snap_hexdump("hdr-now ", fva, cp, 128);
      fprintf(stderr, "valk-snap: search for the faulting header's bytes 16-63:\n");
      valk_snap_search(ctx, cp + 16, 48, fva + 16, 8);
   }

   for (unsigned i = 0; i < nfirst && i < 3; i++) {
      const uint8_t *lb = valk_snap_lookup(ctx, first_lines[i], &mva, &mlen);
      if (lb && first_lines[i] + 64 <= mva + mlen) {
         fprintf(stderr, "valk-snap: search for changed line 0x%" PRIx64 ":\n",
                 first_lines[i]);
         valk_snap_search(ctx, lb + (first_lines[i] - mva), 64, first_lines[i], 8);
      }
   }
   valk_snap_page_alias(ctx, fva & ~0xfffull);
   for (unsigned i = 0; i < nfirst && i < 2; i++)
      valk_snap_page_alias(ctx, first_lines[i] & ~0xfffull);
   fflush(stderr);
}

static void
panvk_sync_decode_fault(struct panvk_device *dev, const struct panvk_batch *batch,
                        uint64_t jc, const char *what, unsigned gpu_id,
                        struct valk_snapset *ss)
{
   struct pandecode_context *ctx = dev->debug.decode_ctx;
   uint64_t va = jc;
   unsigned n = 0;

   simple_mtx_lock(&ctx->lock);
   do {
      const struct mali_job_header_packed *p =
         PANDECODE_PTR(ctx, va, struct mali_job_header_packed);
      pan_unpack(p, JOB_HEADER, h);

      if (h.exception_status != 0x1) {
         simple_mtx_unlock(&ctx->lock);
         fprintf(stderr,
                 "valk-fault: %s chain 0x%" PRIx64 " job #%u at 0x%" PRIx64
                 ": type %u index %u exception_status 0x%x"
                 " first_incomplete_task %u fault_pointer 0x%" PRIx64
                 " next 0x%" PRIx64 "; batch vtc 0x%" PRIx64 " frag 0x%" PRIx64
                 "\n",
                 what, jc, n, va, (unsigned)h.type, h.index,
                 (unsigned)h.exception_status, (unsigned)h.first_incomplete_task,
                 (uint64_t)h.fault_pointer,
                 h.next, batch->vtc_jc.first_job, batch->frag_jc.first_job);
         fflush(stderr);
         if (ss) {
            simple_mtx_lock(&ctx->lock);
            valk_snap_diff(ctx, ss, va);
            simple_mtx_unlock(&ctx->lock);
            /* Owners of the faulting header and of its 4 KiB page. */
            valk_ev_report(va, 128);
            valk_ev_report(va & ~0xfffull, 0x1000);
         }
         valk_mapcheck("at fault");
         if (batch->vtc_jc.first_job)
            pandecode_jc(ctx, batch->vtc_jc.first_job, gpu_id);
         if (batch->frag_jc.first_job)
            pandecode_jc(ctx, batch->frag_jc.first_job, gpu_id);
         fprintf(stderr, "valk-fault: decode written, aborting\n");
         fflush(NULL);
         abort();
      }
      va = h.next;
      n++;
   } while (va);
   pandecode_map_read_write(ctx);
   simple_mtx_unlock(&ctx->lock);
   valk_snap_free(ss);
}
#endif

/* LOCAL (Valkyrie, RP4-59): skipping the kernel's per-job cache
 * clean+invalidate inside one vkQueueSubmit.
 *
 * panfrost asks the job slot for an L2 clean+invalidate at the start and the
 * end of every job. Inside one submit only the GPU reads what the jobs
 * write, until the submit's out fence signals, and the L2 is shared by all
 * shader cores and both job slots. So on a kernel that takes the rp4pro job
 * bits (device->jm_skip_cache_flush):
 *
 * - SKIP_CACHE_START on every fragment job but the first one of the submit.
 *   Fragment jobs run in submit order, so each starts after the submit's
 *   first fragment job started, i.e. after a clean+invalidate that came
 *   after everything the host wrote before vkQueueSubmit and after the wait
 *   semaphores (each batch's first job waits for them). The slot flush is
 *   also what invalidates the shader cores' texture caches between jobs, so
 *   every fragment job is preceded by a CACHE_FLUSH job that does only that
 *   (panvk_cmd_prepare_fragment_job); without it two fragment jobs in a row
 *   with no slot flush between them sample stale texels (GT4 and God of War
 *   replays on the handheld). Vertex/tiler/compute chains keep their start
 *   flush: it cost nothing measurable (God of War 123.1 fps with or without
 *   it) and covers what they read from earlier fragment jobs or the host.
 *   The gain is all between fragment jobs: keeping their end flush instead
 *   gives none.
 * - SKIP_CACHE_END on every job but the last one submitted. That job waits
 *   for the job submitted before it (queue->sync) and every vertex/tiler
 *   chain is waited for by its own fragment job, so it is the last to
 *   complete: its end-of-job clean writes back what the whole submit wrote
 *   before the out fence, the signal semaphores and vkQueueWaitIdle see it.
 * - No skipping at all for a batch whose memory the host or another device
 *   may touch while the submit is in flight: events (vkGetEventStatus /
 *   host vkSetEvent), query writes (the host polls availability), imported
 *   or exported BOs in its framebuffer or blit (WSI images, dma-bufs).
 * - No skipping in a submit that re-issues a batch (the CPU rewrites job
 *   descriptors after waiting for the previous job), or with PANVK_DEBUG
 *   trace/sync/dump (the CPU reads descriptors back after each job).
 *
 * PANVK_DEBUG=flush_every_job turns it off (flush around every job, as
 * before); the kernel side has panfrost.skip_cache_flush=0. */
struct panvk_submit_flush {
   bool enabled;
   bool slot_started[2]; /* [0] fragment, [1] vertex/tiler */
   const struct panvk_batch *last_batch;
};

static bool
panvk_bo_is_shared(const struct pan_kmod_bo *bo)
{
   return bo && (bo->flags & (PAN_KMOD_BO_FLAG_EXPORTED |
                              PAN_KMOD_BO_FLAG_IMPORTED));
}

static bool
panvk_batch_keeps_flushes(const struct panvk_batch *batch)
{
   if (batch->host_reads ||
       util_dynarray_num_elements(&batch->event_ops,
                                  struct panvk_cmd_event_op))
      return true;

   for (unsigned i = 0; i < batch->fb.bo_count; i++) {
      if (panvk_bo_is_shared(batch->fb.bos[i]))
         return true;
   }

   return panvk_bo_is_shared(batch->blit.src) ||
          panvk_bo_is_shared(batch->blit.dst);
}

static uint32_t
panvk_submit_flush_bits(struct panvk_submit_flush *fl,
                        const struct panvk_batch *batch, unsigned slot,
                        bool last_job_of_batch)
{
   bool started = fl->slot_started[slot];

   fl->slot_started[slot] = true;

   if (!fl->enabled || panvk_batch_keeps_flushes(batch))
      return 0;

   uint32_t bits = 0;

   if (started && slot == 0)
      bits |= PANVK_PANFROST_JD_REQ_SKIP_CACHE_START;

   if (!(last_job_of_batch && batch == fl->last_batch))
      bits |= PANVK_PANFROST_JD_REQ_SKIP_CACHE_END;

   return bits;
}

/* LOCAL (Valkyrie, RP4-54): the BOs each submit lists.
 *
 * When a process dies, the kernel closes its GEM handles (drm_gem_release)
 * before panfrost's postclose stops its jobs. Closing the last handle of a BO
 * unmaps it from the GPU unless a job that is still queued or running lists it
 * in its BO handles (the job holds a reference to the mapping). A job that is
 * still running then reads an unmapped page and faults ("CPU page table has
 * no entry"). The jobs read far more than the batch's own BOs: device memory
 * (vertex and index buffers, textures, storage buffers), descriptor pools,
 * shaders.
 *
 * So the last batch of each vkQueueSubmit also lists every BO of the device
 * (panvk_device::live_bos, from a list rebuilt only when that set changes).
 * Its last job completes after every other job of the submit (see struct
 * panvk_submit_flush), so while any job of the submit is queued or running,
 * that job is too and keeps all the mappings. Every job listing them all
 * would cost ~0.35 us of kernel time per BO and submit (vkmark on the G77):
 * with ~100 passes per frame and a few hundred BOs, milliseconds per frame.
 * A batch that is issued again (command buffer submitted more than once)
 * lists them as well: the CPU waits for the GPU before re-issuing each such
 * batch (panvk_queue_submit_batch), so a vkQueueSubmit of re-used command
 * buffers lasts as long as its GPU work, and a kill there would otherwise
 * leave the running batch without the list; the kernel time is nothing next
 * to that wait. What this leaves open: a kill in the middle of a
 * vkQueueSubmit of fresh batches, between its ioctls, while earlier jobs of
 * it run and no earlier submit's last job is left on the GPU.
 *
 * Listing more BOs adds no ordering: every listed BO is an implicit "write"
 * dependency on the earlier jobs listing it, and the last job already
 * completes after all of them. The vertex/tiler chains that overlap earlier
 * fragment jobs (vtc_indep in panvk_queue_submit_batch) still list only their
 * tiler heap, which is why the tiler heaps stay out of live_bos (see
 * panvk_priv_bo_create): the heap ring relies on the next batch on a heap
 * waiting only for the previous batch on it. Shared (imported or exported)
 * BOs stay out too: listing them would order our jobs after other processes'
 * use of them (the compositor's); the batches that render to or blit them
 * list them, as before.
 *
 * dev->live_bos.lock is held from the copy of the handles until the batch's
 * ioctls are done: another thread may free memory (or a driver BO) this
 * submit does not use, and a handle closed in between makes PANFROST_SUBMIT
 * fail (ENOENT) and the queue lost. */
static void
panvk_queue_add_submit_bo(struct panvk_gpu_queue *queue, uint32_t handle)
{
   unsigned words =
      util_dynarray_num_elements(&queue->live_bo_mask, BITSET_WORD);

   if (handle >= words * BITSET_WORDBITS) {
      unsigned new_words = MAX2(BITSET_WORDS(handle + 1), 2 * words);
      BITSET_WORD *w = util_dynarray_grow(&queue->live_bo_mask, BITSET_WORD,
                                          new_words - words);
      memset(w, 0, (new_words - words) * sizeof(*w));
   }

   BITSET_WORD *mask = queue->live_bo_mask.data;
   if (BITSET_TEST(mask, handle))
      return;

   BITSET_SET(mask, handle);
   util_dynarray_append(&queue->submit_bos, handle);
}

/* Empty the batch's BO list and its bitmask. */
static void
panvk_queue_reset_submit_bos(struct panvk_gpu_queue *queue)
{
   BITSET_WORD *mask = queue->live_bo_mask.data;

   util_dynarray_foreach(&queue->submit_bos, uint32_t, handle)
      BITSET_CLEAR(mask, *handle);
   util_dynarray_clear(&queue->submit_bos);
}

/* Called with dev->live_bos.lock held. */
static void
panvk_queue_refresh_live_bos_locked(struct panvk_gpu_queue *queue)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);

   simple_mtx_assert_locked(&dev->live_bos.lock);

   if (queue->live_bos_gen != dev->live_bos.gen) {
      util_dynarray_clear(&queue->live_bos);

      util_dynarray_foreach(&dev->live_bos.bos, struct pan_kmod_bo *, bo) {
         if (!panvk_bo_is_shared(*bo))
            util_dynarray_append(&queue->live_bos, pan_kmod_bo_handle(*bo));
      }

      queue->live_bos_gen = dev->live_bos.gen;
   }
}

static VkResult
panvk_queue_submit_batch(struct panvk_gpu_queue *queue,
                         struct panvk_cmd_buffer *cmdbuf,
                         struct panvk_batch *batch, uint32_t *bos,
                         unsigned nr_bos, uint32_t *in_fences,
                         unsigned nr_in_fences,
                         struct panvk_submit_flush *flush)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   struct panvk_physical_device *phys_dev =
      to_panvk_physical_device(dev->vk.physical);
   int ret;

   // Hack
   if (!batch->issued &&
       !util_dynarray_num_elements(&batch->job_tmpl_sizes, uint32_t)) {
      util_dynarray_foreach(&batch->jobs, void *, jobp) {
         const uint32_t *w = *jobp;
         uint32_t size = panvk_job_desc_size(w);
         memcpy(util_dynarray_grow_bytes(&batch->job_tmpl_blob, 1, size), w,
                size);
         util_dynarray_append(&batch->job_tmpl_sizes, size);
      }
   }

   /* Reset the batch if it's already been issued */
   if (batch->issued) {
      /* The job headers and tiler descriptors are rewritten in place, so the
       * previous issue of this batch must be done with them. It might still
       * be queued if the command buffer is submitted more than once
       * (VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT, or several times in
       * the same vkQueueSubmit). All submits are ordered on queue->sync,
       * which is the only GPU queue on JM, so waiting for it is enough. */
      ret = pan_kmod_sync_wait(dev->kmod.dev, &queue->sync, 1, INT64_MAX,
                               DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
      if (ret)
         return vk_queue_set_lost(&queue->vk, "syncobj wait failed: %m");

      unsigned idx = 0;
      uint64_t off = 0;

      util_dynarray_foreach(&batch->job_tmpl_sizes, uint32_t, sz) {
         void *job = *util_dynarray_element(&batch->jobs, void *, idx++);
         memcpy(job, (const char *)batch->job_tmpl_blob.data + off, *sz);
         off += *sz;
      }

      /* Reset the tiler before re-issuing the batch */
      if (batch->tiler.ctx_descs.cpu) {
         memcpy(batch->tiler.heap_desc.cpu, &batch->tiler.heap_templ,
                sizeof(batch->tiler.heap_templ));

         struct mali_tiler_context_packed *ctxs = batch->tiler.ctx_descs.cpu;

         for (uint32_t i = 0; i < batch->fb.layer_count; i++)
            panvk_per_arch(cmd_init_layer_tiler_ctx)(
               &ctxs[i], &batch->tiler.ctx_templ, i);
      }

      /* We don't keep track of BO <-> job relationship, so let's just flush the
       * whole desc pool for now. */
      panvk_pool_flush_maps(&cmdbuf->desc_pool);
   }

   /* Flush pending synchronization requests before submitting the job, to
    * make sure things are GPU-visible. */
   pan_kmod_flush_bo_map_syncs(dev->kmod.dev);

#if PAN_ARCH == 9
   /* LOCAL (Valkyrie V4): let the vertex/tiler chain of this batch run while
    * the fragment jobs of earlier batches still run, when nothing recorded
    * between them asks for that order (batch->no_frag_dep).
    *
    * in_fences[0] is queue->sync, the last job submitted: drop it, or
    * replace it with an older fragment job (below). The kernel also orders
    * every job after
    * all earlier jobs that list one of its BOs (implicit fences, always
    * "write"), and the descriptor pool, sample position and attachment BOs
    * are shared between batches, so the chain only lists its tiler heap: the next batch that uses that heap then waits
    * for this batch's fragment job, which reads it. That job lists the
    * batch's BOs and keeps them mapped if the process dies (RP4-54, see
    * panvk_queue_add_submit_bo()).
    *
    * Only batches with a fragment job do this: that job waits for this chain
    * and runs after earlier fragment jobs (one job slot, in order), so
    * queue->sync still signals after all work submitted so far once the batch
    * is submitted. */
   uint32_t vtc_heap_bo;
   uint32_t *vtc_bos = bos, *vtc_in_fences = in_fences;
   unsigned vtc_nr_bos = nr_bos, vtc_nr_in_fences = nr_in_fences;
   bool vtc_indep = batch->no_frag_dep && batch->vtc_jc.first_job &&
                    batch->frag_jc.first_job && !batch->issued &&
                    !util_dynarray_num_elements(&batch->event_ops,
                                                struct panvk_cmd_event_op) &&
                    !cmdbuf->state.uses_poly_heap &&
                    dev->tiler_heap_alt_count && nr_in_fences >= 1 &&
                    in_fences[0] == queue->sync;
   if (vtc_indep && !queue->frag_syncs[0]) {
      /* The kernel takes two jobs per slot of this file (no ring, see
       * create_gpu_queue): the tiler heap, listed below, is the only thing
       * this chain waits for. */
      vtc_in_fences++;
      vtc_nr_in_fences--;
   } else if (vtc_indep) {
      /* The heap ring alone does not bound the jobs on the GPU (RP4-25): a
       * fragment-only batch (clear, resolve) is ordered after the previous
       * fragment job only by the shared BOs, and the kernel scheduler lets a
       * job through as soon as an earlier job of the same slot is scheduled,
       * not done. Two fragment jobs could then sit on slot 0 while two
       * chains run on slot 1: four jobs of one address space, one more than
       * panfrost allows (panfrost_mmu_as_get WARN_ON(as_count >=
       * NUM_JOB_SLOTS + 1)). So instead of queue->sync the chain waits for
       * the third-last fragment job: with two fragment jobs on the GPU, the
       * second chain after them waits for the older one, hence at most three
       * jobs. When every batch draws (heaps in turn) this is the fence the
       * heap ring already waits for. in_fences is this batch's own copy and
       * the fragment job of an overlapping batch only waits on queue->sync,
       * so it can be changed in place. */
      in_fences[0] = queue->frag_syncs[queue->frag_sync_idx];
   }
   if (vtc_indep) {
      if (batch->tiler_heap) {
         vtc_heap_bo = pan_kmod_bo_handle(batch->tiler_heap->bo);
         vtc_bos = &vtc_heap_bo;
         vtc_nr_bos = 1;
      } else {
         vtc_nr_bos = 0;
      }
   }
#else
   uint32_t *vtc_bos = bos, *vtc_in_fences = in_fences;
   unsigned vtc_nr_bos = nr_bos, vtc_nr_in_fences = nr_in_fences;
#endif

   if (batch->vtc_jc.first_job) {
      struct drm_panfrost_submit submit = {
         .bo_handles = (uintptr_t)vtc_bos,
         .bo_handle_count = vtc_nr_bos,
         .in_syncs = (uintptr_t)vtc_in_fences,
         .in_sync_count = vtc_nr_in_fences,
         .out_sync = queue->sync,
         .jc = batch->vtc_jc.first_job,
         .requirements =
            (batch->needs_cycle_count ? PANFROST_JD_REQ_CYCLE_COUNT : 0) |
            panvk_submit_flush_bits(flush, batch, 1,
                                    !batch->frag_jc.first_job),
         .jm_ctx_handle = queue->jm_ctx,
      };

#if PAN_ARCH == 9
      struct valk_snapset *valk_ss =
         PANVK_DEBUG(SYNC) ? valk_snap_take(dev, cmdbuf, submit.jc, 0) : NULL;
#endif
      ret = pan_kmod_ioctl(dev->drm_fd, DRM_IOCTL_PANFROST_SUBMIT, &submit);
      if (ret)
         return vk_queue_set_lost(&queue->vk, "PANFROST_SUBMIT failed: %m");
      VALK_STAT_ADD(vtc_jobs, 1);

      VkResult result = panvk_queue_track_job(queue);
      if (result != VK_SUCCESS)
         return result;

      if (PANVK_DEBUG(TRACE) || PANVK_DEBUG(SYNC)) {
         ret = pan_kmod_sync_wait(dev->kmod.dev, &submit.out_sync, 1,
                                  INT64_MAX, 0, NULL);
         assert(!ret);

         /* If we want to read the descriptors back, we need to invalidate the
          * whole desc pool, otherwise we might end up with stale data. */
         panvk_pool_invalidate_maps(&cmdbuf->desc_pool);
         pan_kmod_flush_bo_map_syncs(dev->kmod.dev);
      }

      if (PANVK_DEBUG(TRACE)) {
         pandecode_jc(dev->debug.decode_ctx, batch->vtc_jc.first_job,
                      phys_dev->kmod.dev->props.gpu_id);
      }

      if (PANVK_DEBUG(DUMP))
         pandecode_dump_mappings(dev->debug.decode_ctx);

      if (PANVK_DEBUG(SYNC)) {
#if PAN_ARCH == 9
         panvk_sync_decode_fault(dev, batch, submit.jc, "vtc",
                                 phys_dev->kmod.dev->props.gpu_id, valk_ss);
#else
         pandecode_abort_on_fault(dev->debug.decode_ctx, submit.jc,
                                  phys_dev->kmod.dev->props.gpu_id);
#endif
      }
   }

   if (batch->frag_jc.first_job) {
      struct drm_panfrost_submit submit = {
         .bo_handles = (uintptr_t)bos,
         .bo_handle_count = nr_bos,
         .out_sync = queue->sync,
         .jc = batch->frag_jc.first_job,
         .requirements = PANFROST_JD_REQ_FS |
                         panvk_submit_flush_bits(flush, batch, 0, true),
         .jm_ctx_handle = queue->jm_ctx,
      };

      if (batch->vtc_jc.first_job) {
         submit.in_syncs = (uintptr_t)(&queue->sync);
         submit.in_sync_count = 1;
      } else {
         submit.in_syncs = (uintptr_t)in_fences;
         submit.in_sync_count = nr_in_fences;
      }

#if PAN_ARCH == 9
      struct valk_snapset *valk_ss =
         PANVK_DEBUG(SYNC) ? valk_snap_take(dev, cmdbuf, submit.jc, 1) : NULL;
#endif
      ret = pan_kmod_ioctl(dev->drm_fd, DRM_IOCTL_PANFROST_SUBMIT, &submit);
      if (ret)
         return vk_queue_set_lost(&queue->vk, "PANFROST_SUBMIT failed: %m");
      VALK_STAT_ADD(frag_jobs, 1);

#if PAN_ARCH == 9
      /* Every fragment job enters the ring, see vtc_indep above. */
      if (queue->frag_syncs[0]) {
         struct drm_syncobj_transfer xfer = {
            .src_handle = queue->sync,
            .dst_handle = queue->frag_syncs[queue->frag_sync_idx],
         };

         ret = pan_kmod_ioctl(dev->drm_fd, DRM_IOCTL_SYNCOBJ_TRANSFER, &xfer);
         if (ret)
            return vk_queue_set_lost(&queue->vk,
                                     "SYNCOBJ_TRANSFER failed: %m");

         queue->frag_sync_idx =
            (queue->frag_sync_idx + 1) % PANVK_JM_FRAG_HISTORY;
      }
#endif

      VkResult result = panvk_queue_track_job(queue);
      if (result != VK_SUCCESS)
         return result;

      if (PANVK_DEBUG(TRACE) || PANVK_DEBUG(SYNC)) {
         ret = pan_kmod_sync_wait(dev->kmod.dev, &submit.out_sync, 1,
                                  INT64_MAX, 0, NULL);
         assert(!ret);

         /* If we want to read the descriptors back, we need to invalidate the
          * whole desc pool, otherwise we might end up with stale data. */
         panvk_pool_invalidate_maps(&cmdbuf->desc_pool);
         pan_kmod_flush_bo_map_syncs(dev->kmod.dev);
      }

      if (PANVK_DEBUG(TRACE))
         pandecode_jc(dev->debug.decode_ctx, batch->frag_jc.first_job,
                      phys_dev->kmod.dev->props.gpu_id);

      if (PANVK_DEBUG(DUMP))
         pandecode_dump_mappings(dev->debug.decode_ctx);

      if (PANVK_DEBUG(SYNC)) {
#if PAN_ARCH == 9
         panvk_sync_decode_fault(dev, batch, submit.jc, "frag",
                                 phys_dev->kmod.dev->props.gpu_id, valk_ss);
#else
         pandecode_abort_on_fault(dev->debug.decode_ctx, submit.jc,
                                  phys_dev->kmod.dev->props.gpu_id);
#endif
      }
   }

   if (PANVK_DEBUG(TRACE))
      pandecode_next_frame(dev->debug.decode_ctx);

   batch->issued = true;
   return VK_SUCCESS;
}

static void
panvk_queue_transfer_sync(struct panvk_gpu_queue *queue, uint32_t syncobj)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   ASSERTED int ret;

   struct drm_syncobj_handle handle = {
      .handle = queue->sync,
      .flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE,
      .fd = -1,
   };

   ret = pan_kmod_ioctl(dev->drm_fd, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &handle);
   assert(!ret);
   assert(handle.fd >= 0);

   handle.handle = syncobj;
   ret = pan_kmod_ioctl(dev->drm_fd, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &handle);
   assert(!ret);

   close(handle.fd);
}

static void
panvk_add_wait_event_syncobjs(struct panvk_device *dev,
                              struct panvk_batch *batch, uint32_t *in_fences,
                              unsigned *nr_in_fences)
{
   util_dynarray_foreach(&batch->event_ops, struct panvk_cmd_event_op, op) {
      switch (op->type) {
      case PANVK_EVENT_OP_SET:
         /* Nothing to do yet */
         break;
      case PANVK_EVENT_OP_RESET:
         /* Nothing to do yet */
         break;
      case PANVK_EVENT_OP_WAIT: {
         /* LOCAL (Valkyrie): PANFROST_SUBMIT fails (EINVAL, device lost)
          * on a syncobj without a fence. panvk_per_arch(QueueSubmit2) holds
          * a submit until the host sets an event nothing else sets, so
          * here the event was set: a vkCmdResetEvent of the same submit
          * (run when its batch was submitted) dropped the fence of a
          * vkSetEvent the host did while the submit was held. The event
          * counts as set then; with valid usage nothing else gets here. */
         int fd = -1;
         if (!pan_kmod_sync_export_file(dev->kmod.dev, op->event->syncobj,
                                        &fd)) {
            close(fd);
            in_fences[(*nr_in_fences)++] = op->event->syncobj;
         }
         break;
      }
      default:
         UNREACHABLE("bad panvk_cmd_event_op type\n");
      }
   }
}

static void
panvk_signal_event_syncobjs(struct panvk_gpu_queue *queue,
                            struct panvk_batch *batch)
{
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);

   util_dynarray_foreach(&batch->event_ops, struct panvk_cmd_event_op, op) {
      switch (op->type) {
      case PANVK_EVENT_OP_SET: {
         panvk_queue_transfer_sync(queue, op->event->syncobj);
         break;
      }
      case PANVK_EVENT_OP_RESET: {
         struct panvk_event *event = op->event;

         struct drm_syncobj_array objs = {
            .handles = (uint64_t)(uintptr_t)&event->syncobj,
            .count_handles = 1};

         ASSERTED int ret = pan_kmod_ioctl(dev->drm_fd,
                                  DRM_IOCTL_SYNCOBJ_RESET, &objs);
         assert(!ret);
         break;
      }
      case PANVK_EVENT_OP_WAIT:
         /* Nothing left to do */
         break;
      default:
         UNREACHABLE("bad panvk_cmd_event_op type\n");
      }
   }
}

VkResult
panvk_per_arch(gpu_queue_submit)(struct vk_queue *vk_queue, struct vk_queue_submit *submit)
{
   struct panvk_gpu_queue *queue = container_of(vk_queue, struct panvk_gpu_queue, vk);
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);
   const int64_t stats_t0 = unlikely(panvk_valk_stats_on) ? os_time_get_nano() : 0;

   unsigned nr_semaphores = submit->wait_count + 1;
   uint32_t semaphores[nr_semaphores];

   semaphores[0] = queue->sync;
   for (unsigned i = 0; i < submit->wait_count; i++) {
      assert(vk_sync_type_is_drm_syncobj(submit->waits[i].sync->type));
      struct vk_drm_syncobj *syncobj =
         vk_sync_as_drm_syncobj(submit->waits[i].sync);

      semaphores[i + 1] = syncobj->syncobj;
   }

   /* LOCAL (Valkyrie, RP4-59): see struct panvk_submit_flush. */
   struct panvk_submit_flush flush = {
      .enabled = dev->jm_skip_cache_flush && !PANVK_DEBUG(TRACE) &&
                 !PANVK_DEBUG(SYNC) && !PANVK_DEBUG(DUMP),
   };

   for (uint32_t j = 0; flush.enabled && j < submit->command_buffer_count;
        ++j) {
      for (uint32_t k = 0; k < j; ++k) {
         if (submit->command_buffers[k] == submit->command_buffers[j])
            flush.enabled = false;
      }

      struct panvk_cmd_buffer *cmdbuf =
         container_of(submit->command_buffers[j], struct panvk_cmd_buffer, vk);

      list_for_each_entry(struct panvk_batch, batch, &cmdbuf->batches, node) {
         if (batch->issued)
            flush.enabled = false;
         if (batch->vtc_jc.first_job || batch->frag_jc.first_job)
            flush.last_batch = batch;
      }
   }

   /* LOCAL (Valkyrie, RP4-54): the last batch with jobs lists every BO, see
    * panvk_queue_add_submit_bo(). */
   const struct panvk_batch *live_batch = NULL;
   for (uint32_t j = submit->command_buffer_count; j-- > 0 && !live_batch;) {
      struct panvk_cmd_buffer *cmdbuf =
         container_of(submit->command_buffers[j], struct panvk_cmd_buffer, vk);

      list_for_each_entry_rev(struct panvk_batch, batch, &cmdbuf->batches,
                              node) {
         if (batch->vtc_jc.first_job || batch->frag_jc.first_job) {
            live_batch = batch;
            break;
         }
      }
   }

   for (uint32_t j = 0; j < submit->command_buffer_count; ++j) {
      struct panvk_cmd_buffer *cmdbuf =
         container_of(submit->command_buffers[j], struct panvk_cmd_buffer, vk);

      list_for_each_entry(struct panvk_batch, batch, &cmdbuf->batches, node) {
         const bool list_live = batch == live_batch || batch->issued;
         /* PANVK_DEBUG=no_live_bos: measurement only (what the RP4-54 list
          * costs); brings back the kill-mid-frame GPU faults. */
         const bool add_live = list_live && !PANVK_DEBUG(NO_LIVE_BOS);

         /* LOCAL (Valkyrie, valkyrie-perf): short BO lists.
          *
          * Each BO a job lists costs kernel time in PANFROST_SUBMIT (handle
          * lookup, mapping reference, reservation lock, an implicit-sync
          * dependency and fence per BO, ~0.4 us each): with the command
          * buffer's pools listed on every job, MK8 spent ~8 ms per frame
          * there. The lists do two jobs, and neither needs the pools:
          *
          * - Lifetime: the submit's last batch (and every re-issued batch)
          *   lists every BO of the device, pools and memory included, and
          *   completes after the other jobs of the submit (RP4-54, see
          *   panvk_queue_add_submit_bo()).
          * - Ordering: our own jobs are ordered explicitly (queue->sync, the
          *   fragment ring, events). Implicit sync is still needed against
          *   other processes for shared BOs (WSI images, dma-bufs), and the
          *   tiler heap ring relies on it, so those stay listed. The sample
          *   positions BO is one cheap entry; it stays too.
          *
          * PANVK_DEBUG=full_bo_lists lists everything, as before. */
         const bool full_lists = list_live || PANVK_DEBUG(FULL_BO_LISTS);

         /* FIXME: should be done at the batch level */
         unsigned nr_bos = panvk_pool_num_bos(&cmdbuf->desc_pool) +
                           panvk_pool_num_bos(&cmdbuf->varying_pool) +
                           panvk_pool_num_bos(&cmdbuf->tls_pool) +
                           util_bitcount(cmdbuf->shared_tls_mask) +
                           batch->fb.bo_count + (batch->blit.src ? 1 : 0) +
                           (batch->blit.dst ? 1 : 0) +
                           (batch->tiler_heap ? 1 : 0) + 1;
         unsigned bo_idx = 0;
         uint32_t bos[nr_bos];

         if (full_lists) {
            panvk_pool_get_bo_handles(&cmdbuf->desc_pool, &bos[bo_idx]);
            bo_idx += panvk_pool_num_bos(&cmdbuf->desc_pool);

            panvk_pool_get_bo_handles(&cmdbuf->varying_pool, &bos[bo_idx]);
            bo_idx += panvk_pool_num_bos(&cmdbuf->varying_pool);

            panvk_pool_get_bo_handles(&cmdbuf->tls_pool, &bos[bo_idx]);
            bo_idx += panvk_pool_num_bos(&cmdbuf->tls_pool);

            u_foreach_bit(c, cmdbuf->shared_tls_mask)
               bos[bo_idx++] = pan_kmod_bo_handle(dev->shared_tls.bos[c]->bo);
         }

         for (unsigned i = 0; i < batch->fb.bo_count; i++) {
            if (full_lists || panvk_bo_is_shared(batch->fb.bos[i]))
               bos[bo_idx++] = pan_kmod_bo_handle(batch->fb.bos[i]);
         }

         if (batch->blit.src &&
             (full_lists || panvk_bo_is_shared(batch->blit.src)))
            bos[bo_idx++] = pan_kmod_bo_handle(batch->blit.src);

         if (batch->blit.dst &&
             (full_lists || panvk_bo_is_shared(batch->blit.dst)))
            bos[bo_idx++] = pan_kmod_bo_handle(batch->blit.dst);

         /* A batch that prepared a tiler context lists its heap even
          * without tiler jobs: its fragment job points at the context. */
         if (batch->tiler_heap)
            bos[bo_idx++] = pan_kmod_bo_handle(batch->tiler_heap->bo);

         bos[bo_idx++] = pan_kmod_bo_handle(dev->sample_positions->bo);
         assert(bo_idx <= nr_bos);
         nr_bos = bo_idx;

         /* LOCAL (Valkyrie, RP4-54): each once, and every BO of the device
          * on the submit's last batch and on re-issued batches, see
          * panvk_queue_add_submit_bo(). The lock is held until the batch is
          * submitted. A re-issued batch first waits for the GPU
          * (panvk_queue_submit_batch): do that wait here, without the lock,
          * so other threads can allocate and free meanwhile; nothing else
          * submits to queue->sync in between, so the wait there returns at
          * once. */
         if (list_live) {
            const int64_t w0 = unlikely(panvk_valk_stats_on) && batch->issued
                                  ? os_time_get_nano()
                                  : 0;
            if (batch->issued &&
                pan_kmod_sync_wait(dev->kmod.dev, &queue->sync, 1, INT64_MAX,
                                   DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL))
               return vk_queue_set_lost(&queue->vk,
                                        "syncobj wait failed: %m");
            if (w0) {
               VALK_STAT_ADD(reissued, 1);
               VALK_STAT_ADD(reissue_wait_ns, os_time_get_nano() - w0);
            }

            if (add_live) {
               simple_mtx_lock(&dev->live_bos.lock);
               panvk_queue_refresh_live_bos_locked(queue);
               util_dynarray_foreach(&queue->live_bos, uint32_t, handle)
                  panvk_queue_add_submit_bo(queue, *handle);
            }
         }

         for (unsigned i = 0; i < nr_bos; i++)
            panvk_queue_add_submit_bo(queue, bos[i]);

         uint32_t *submit_bos = queue->submit_bos.data;
         unsigned nr_submit_bos =
            util_dynarray_num_elements(&queue->submit_bos, uint32_t);
         VALK_STAT_ADD(batches, 1);
         VALK_STAT_ADD(bos, nr_submit_bos);

         unsigned nr_in_fences = 0;
         unsigned max_wait_event_syncobjs = util_dynarray_num_elements(
            &batch->event_ops, struct panvk_cmd_event_op);
         uint32_t in_fences[nr_semaphores + max_wait_event_syncobjs];
         memcpy(in_fences, semaphores, nr_semaphores * sizeof(*in_fences));
         nr_in_fences += nr_semaphores;

         panvk_add_wait_event_syncobjs(dev, batch, in_fences, &nr_in_fences);

         VkResult result =
            panvk_queue_submit_batch(queue, cmdbuf, batch, submit_bos,
                                     nr_submit_bos, in_fences, nr_in_fences,
                                     &flush);
         if (add_live)
            simple_mtx_unlock(&dev->live_bos.lock);
         panvk_queue_reset_submit_bos(queue);
         if (result != VK_SUCCESS)
            return result;

         panvk_signal_event_syncobjs(queue, batch);
      }
   }

   /* Transfer the out fence to signal semaphores */
   for (unsigned i = 0; i < submit->signal_count; i++) {
      assert(vk_sync_type_is_drm_syncobj(submit->signals[i].sync->type));
      struct vk_drm_syncobj *syncobj =
         vk_sync_as_drm_syncobj(submit->signals[i].sync);

      panvk_queue_transfer_sync(queue, syncobj->syncobj);
   }

   if (unlikely(panvk_valk_stats_on)) {
      VALK_STAT_ADD(submits, 1);
      VALK_STAT_ADD(submit_ns, os_time_get_nano() - stats_t0);
      panvk_valk_stats_print();
   }

   return VK_SUCCESS;
}

VkResult
panvk_per_arch(create_gpu_queue)(struct panvk_device *device,
                                 const VkDeviceQueueCreateInfo *create_info,
                                 uint32_t queue_idx,
                                 struct vk_queue **out_queue)
{
   const VkDeviceQueueGlobalPriorityCreateInfoKHR *priority_info =
      vk_find_struct_const(create_info->pNext,
                           DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR);
   const VkQueueGlobalPriorityKHR priority =
      priority_info ? priority_info->globalPriority
                    : VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR;

   struct panvk_gpu_queue *queue = vk_zalloc(&device->vk.alloc, sizeof(*queue), 8,
                                         VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!queue)
      return panvk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result =
      vk_queue_init(&queue->vk, &device->vk, create_info, queue_idx);
   if (result != VK_SUCCESS)
      goto err_free_queue;

   int ret = pan_kmod_sync_create(device->kmod.dev, DRM_SYNCOBJ_CREATE_SIGNALED,
                                  &queue->sync);
   if (ret) {
      result = panvk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto err_finish_queue;
   }

   /* The default context is medium priority, other priorities need a
    * dedicated JM context. Only priorities the kernel allows are advertised. */
   if (priority == VK_QUEUE_GLOBAL_PRIORITY_REALTIME_KHR) {
      result = panvk_error(device, VK_ERROR_NOT_PERMITTED_KHR);
      goto err_destroy_sync;
   }

   if (priority != VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR) {
      struct drm_panfrost_jm_ctx_create ctx_create = {
         .priority = priority == VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR
                        ? PANFROST_JM_CTX_PRIORITY_LOW
                        : PANFROST_JM_CTX_PRIORITY_HIGH,
      };

      ret = pan_kmod_ioctl(device->drm_fd, DRM_IOCTL_PANFROST_JM_CTX_CREATE,
                           &ctx_create);
      if (ret) {
         result = panvk_error(device, errno == EPERM || errno == EACCES
                                         ? VK_ERROR_NOT_PERMITTED_KHR
                                         : VK_ERROR_INITIALIZATION_FAILED);
         goto err_destroy_sync;
      }

      queue->jm_ctx = ctx_create.handle;
   }

#if PAN_ARCH == 9
   /* Only where the kernel allows a file three jobs on the GPU. */
   if (device->tiler_heap_alt_count && device->jm_bound_jobs) {
      for (uint32_t i = 0; i < PANVK_JM_FRAG_HISTORY; i++) {
         ret = pan_kmod_sync_create(device->kmod.dev,
                                    DRM_SYNCOBJ_CREATE_SIGNALED,
                                    &queue->frag_syncs[i]);
         if (ret) {
            result = panvk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
            goto err_destroy_frag_syncs;
         }
      }
   }
#endif

   queue->pending_jobs_fd = -1;
   simple_mtx_init(&queue->pending_jobs_lock, mtx_plain);
   util_dynarray_init(&queue->live_bos, NULL);
   util_dynarray_init(&queue->submit_bos, NULL);
   util_dynarray_init(&queue->live_bo_mask, NULL);
   queue->live_bos_gen = UINT64_MAX;
   queue->vk.driver_submit = panvk_per_arch(gpu_queue_submit);
   *out_queue = &queue->vk;
   return VK_SUCCESS;

#if PAN_ARCH == 9
err_destroy_frag_syncs:
   for (uint32_t i = 0; i < PANVK_JM_FRAG_HISTORY; i++) {
      if (queue->frag_syncs[i])
         pan_kmod_sync_destroy(device->kmod.dev, queue->frag_syncs[i]);
   }
   if (queue->jm_ctx) {
      struct drm_panfrost_jm_ctx_destroy ctx_destroy = {
         .handle = queue->jm_ctx,
      };

      pan_kmod_ioctl(device->drm_fd, DRM_IOCTL_PANFROST_JM_CTX_DESTROY,
                     &ctx_destroy);
   }
#endif

err_destroy_sync:
   pan_kmod_sync_destroy(device->kmod.dev, queue->sync);

err_finish_queue:
   vk_queue_finish(&queue->vk);

err_free_queue:
   vk_free(&device->vk.alloc, queue);
   return result;
}

void panvk_per_arch(destroy_gpu_queue)(struct vk_queue *vk_queue)
{
   struct panvk_gpu_queue *queue = container_of(vk_queue, struct panvk_gpu_queue, vk);
   struct panvk_device *dev = to_panvk_device(vk_queue->base.device);

   vk_queue_finish(&queue->vk);
   if (queue->pending_jobs_fd >= 0)
      close(queue->pending_jobs_fd);
   simple_mtx_destroy(&queue->pending_jobs_lock);
   util_dynarray_fini(&queue->live_bos);
   util_dynarray_fini(&queue->submit_bos);
   util_dynarray_fini(&queue->live_bo_mask);
   if (queue->jm_ctx) {
      struct drm_panfrost_jm_ctx_destroy ctx_destroy = {
         .handle = queue->jm_ctx,
      };

      pan_kmod_ioctl(dev->drm_fd, DRM_IOCTL_PANFROST_JM_CTX_DESTROY,
                     &ctx_destroy);
   }
   for (uint32_t i = 0; i < PANVK_JM_FRAG_HISTORY; i++) {
      if (queue->frag_syncs[i])
         pan_kmod_sync_destroy(dev->kmod.dev, queue->frag_syncs[i]);
   }
   pan_kmod_sync_destroy(dev->kmod.dev, queue->sync);
   vk_free(&dev->vk.alloc, queue);
}

VkResult
panvk_per_arch(gpu_queue_check_status)(struct vk_queue *vk_queue)
{
   struct panvk_gpu_queue *queue =
      container_of(vk_queue, struct panvk_gpu_queue, vk);

   return panvk_queue_poll_job_errors(queue);
}

/* LOCAL (Valkyrie): vkCmdWaitEvents may wait for an event that the host sets
 * with vkSetEvent after vkQueueSubmit (outside a render pass). Until then the
 * event's syncobj has no fence, the kernel can't wait for it
 * (PANFROST_SUBMIT fails with EINVAL, which was reported as device lost),
 * and the submit can't block: the thread that is going to set the event may
 * be this one.
 *
 * JM has emulated timeline semaphores, so the runtime queues submits
 * (VK_QUEUE_SUBMIT_MODE_DEFERRED, or THREADED) and only hands one to
 * gpu_queue_submit once its timeline waits are ready. So each event has a
 * timeline semaphore that vkSetEvent signals (panvk_event::host_sem), and a
 * submit that waits for an event nothing has set yet (no fence, not set by an
 * earlier command of the same call) also waits for the next value of it.
 * vkSetEvent signals the syncobj first, then the semaphore, which flushes
 * the queue.
 *
 * Whether the syncobj has a fence when the submit reaches the kernel depends
 * on the event operations that run before it in queue order: those of the
 * submits already held on the queue, then those of the earlier batches of
 * this call (panvk_signal_event_syncobjs() runs them when each batch is
 * submitted). The last SET or RESET of the event among them decides: a SET
 * gives it a fence (no host wait, the host may never set it), a RESET drops
 * the fence (host wait, whatever the syncobj holds now). With neither, the
 * syncobj as it is now decides. */
struct panvk_event_queue_op {
   struct panvk_event *event;
   bool set;
};

static struct panvk_event_queue_op *
panvk_find_event_op(struct util_dynarray *ops, const struct panvk_event *event)
{
   util_dynarray_foreach(ops, struct panvk_event_queue_op, q) {
      if (q->event == event)
         return q;
   }
   return NULL;
}

/* Records op if it is a SET/RESET: the last one per event, in queue order. */
static void
panvk_record_event_op(struct util_dynarray *ops,
                      const struct panvk_cmd_event_op *op)
{
   if (op->type == PANVK_EVENT_OP_WAIT)
      return;

   const struct panvk_event_queue_op q = {
      .event = op->event,
      .set = op->type == PANVK_EVENT_OP_SET,
   };
   struct panvk_event_queue_op *prev = panvk_find_event_op(ops, op->event);
   if (prev)
      *prev = q;
   else
      util_dynarray_append(ops, q);
}

VKAPI_ATTR VkResult VKAPI_CALL
panvk_per_arch(QueueSubmit2)(VkQueue _queue, uint32_t submitCount,
                             const VkSubmitInfo2 *pSubmits, VkFence _fence)
{
   VK_FROM_HANDLE(vk_queue, vk_queue, _queue);
   struct panvk_device *dev = to_panvk_device(vk_queue->base.device);

   if (vk_queue->queue_family_index != PANVK_QUEUE_FAMILY_GPU ||
       vk_queue->submit.mode == VK_QUEUE_SUBMIT_MODE_IMMEDIATE)
      return vk_common_QueueSubmit2(_queue, submitCount, pSubmits, _fence);

   struct util_dynarray queue_ops, extra;
   uint32_t extra_end[submitCount];

   util_dynarray_init(&queue_ops, NULL);
   util_dynarray_init(&extra, NULL);

   /* The submits held on the queue run first. A held submit stays on the
    * list until the driver submit of it has returned (vk_queue_flush(),
    * vk_queue_submit_thread_func()), so none is missed. */
   mtx_lock(&vk_queue->submit.mutex);
   list_for_each_entry(struct vk_queue_submit, held, &vk_queue->submit.submits,
                       link) {
      for (uint32_t c = 0; c < held->command_buffer_count; c++) {
         const struct panvk_cmd_buffer *cmdbuf = container_of(
            held->command_buffers[c], struct panvk_cmd_buffer, vk);

         list_for_each_entry(struct panvk_batch, batch, &cmdbuf->batches,
                             node) {
            util_dynarray_foreach(&batch->event_ops,
                                  struct panvk_cmd_event_op, op)
               panvk_record_event_op(&queue_ops, op);
         }
      }
   }
   mtx_unlock(&vk_queue->submit.mutex);

   for (uint32_t i = 0; i < submitCount; i++) {
      for (uint32_t c = 0; c < pSubmits[i].commandBufferInfoCount; c++) {
         VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf,
                        pSubmits[i].pCommandBufferInfos[c].commandBuffer);

         list_for_each_entry(struct panvk_batch, batch, &cmdbuf->batches,
                             node) {
            util_dynarray_foreach(&batch->event_ops,
                                  struct panvk_cmd_event_op, op) {
               struct panvk_event *event = op->event;

               /* Waits of a batch come before its SET/RESET (both close
                * the batch), so this is the queue order. */
               if (op->type != PANVK_EVENT_OP_WAIT) {
                  panvk_record_event_op(&queue_ops, op);
                  continue;
               }

               const struct panvk_event_queue_op *prev =
                  panvk_find_event_op(&queue_ops, event);
               if (prev && prev->set)
                  continue;

               /* Read before the syncobj, see panvk_per_arch(SetEvent). */
               uint64_t next_set = p_atomic_read(&event->host_sets) + 1;

               /* Exporting a sync file works when the syncobj has a fence,
                * signaled or not, and fails (EINVAL) when it has none. A
                * zero-timeout DRM_IOCTL_SYNCOBJ_WAIT can't tell: it refuses
                * WAIT_AVAILABLE (timeline waits only) and times out on a
                * pending fence too. A RESET before the wait drops the fence
                * the syncobj has now. */
               int fd = -1;
               if (!prev &&
                   !pan_kmod_sync_export_file(dev->kmod.dev, event->syncobj,
                                              &fd)) {
                  close(fd);
                  continue;
               }

               VkSemaphoreSubmitInfo wait = {
                  .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                  .semaphore = event->host_sem,
                  .value = next_set,
                  .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
               };
               util_dynarray_append(&extra, wait);
            }
         }
      }
      extra_end[i] = util_dynarray_num_elements(&extra, VkSemaphoreSubmitInfo);
   }

   util_dynarray_fini(&queue_ops);

   if (!util_dynarray_num_elements(&extra, VkSemaphoreSubmitInfo)) {
      util_dynarray_fini(&extra);
      return vk_common_QueueSubmit2(_queue, submitCount, pSubmits, _fence);
   }

   VkSubmitInfo2 submits[submitCount];
   VkSemaphoreSubmitInfo *waits[submitCount];
   VkResult result = VK_SUCCESS;
   const VkSemaphoreSubmitInfo *extra_waits = extra.data;

   for (uint32_t i = 0; i < submitCount; i++) {
      uint32_t start = i ? extra_end[i - 1] : 0;
      uint32_t count = extra_end[i] - start;
      uint32_t old_count = pSubmits[i].waitSemaphoreInfoCount;

      submits[i] = pSubmits[i];
      waits[i] = NULL;
      if (!count)
         continue;

      waits[i] = malloc((old_count + count) * sizeof(*waits[i]));
      if (!waits[i]) {
         result = panvk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         continue;
      }

      if (old_count) {
         memcpy(waits[i], pSubmits[i].pWaitSemaphoreInfos,
                old_count * sizeof(*waits[i]));
      }
      memcpy(&waits[i][old_count], &extra_waits[start],
             count * sizeof(*waits[i]));
      submits[i].waitSemaphoreInfoCount = old_count + count;
      submits[i].pWaitSemaphoreInfos = waits[i];
   }

   if (result == VK_SUCCESS)
      result = vk_common_QueueSubmit2(_queue, submitCount, submits, _fence);

   for (uint32_t i = 0; i < submitCount; i++)
      free(waits[i]);
   util_dynarray_fini(&extra);

   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
panvk_per_arch(QueueWaitIdle)(VkQueue _queue)
{
   VK_FROM_HANDLE(panvk_gpu_queue, queue, _queue);
   struct panvk_device *dev = to_panvk_device(queue->vk.base.device);

   /* With threaded submission (e.g. wait-before-signal on emulated timeline
    * semaphores), some submits may not have reached the kernel yet, so
    * waiting on queue->sync isn't enough. */
   if (queue->vk.submit.mode == VK_QUEUE_SUBMIT_MODE_THREADED) {
      VkResult result = vk_common_QueueWaitIdle(_queue);
      if (result != VK_SUCCESS)
         return result;

      return panvk_queue_poll_job_errors(queue);
   }

   if (vk_device_is_lost(&dev->vk)) {
      /* Check printf buffer one more time before exiting */
      u_printf_with_ctx(stdout, &dev->printf.ctx);
      return VK_ERROR_DEVICE_LOST;
   }

   int ret = pan_kmod_sync_wait(dev->kmod.dev, &queue->sync, 1, INT64_MAX,
                                DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL, NULL);
   if (ret)
      return vk_queue_set_lost(&queue->vk, "syncobj wait failed: %m");

   return panvk_queue_poll_job_errors(queue);
}
