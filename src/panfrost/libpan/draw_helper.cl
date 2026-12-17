/*
 * Copyright 2025 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#include "compiler/libcl/libcl.h"
#include "compiler/libcl/libcl_vk.h"
#include "compiler/shader_enums.h"
#include "genxml/gen_macros.h"
#include "lib/pan_encoder.h"
#include "poly/cl/restart.h"
#include "draw_helper.h"
#include "poly/geometry.h"

#if PAN_ARCH >= 10

/* Subgroup size is always 16 on v10+ */
#define SUBGROUP_SIZE 16

KERNEL(SUBGROUP_SIZE * SUBGROUP_SIZE)
panlib_update_prims_generated_query_restart(
   global atomic_uint *prims_generated, uint64_t index_buffer,
   uint32_t index_buffer_size_el, uint32_t cmd_stride,
   constant VkDrawIndexedIndirectCommand *cmd, uint32_t view_count,
   uint32_t compact_prim__11, uint32_t index_bytes_log2__3)
{
   assert(get_sub_group_size() == SUBGROUP_SIZE);

   enum mesa_prim prim = poly_uncompact_prim(compact_prim__11);
   uint32_t index_bytes = 1 << index_bytes_log2__3;
   uint32_t restart_index = (1 << (index_bytes * 8)) - 1;

   uint32_t tid = cl_local_id.x;
   uint32_t draw_id = cl_group_id.x;

   cmd = (constant VkDrawIndexedIndirectCommand *)
      ((uintptr_t) cmd + cmd_stride * draw_id);

   POLY_DECL_UNROLL_RESTART_SCRATCH(scratch, SUBGROUP_SIZE * SUBGROUP_SIZE);
   uint32_t prims_per_instance = poly_count_restart_prims(
      (constant uint32_t *) cmd, index_buffer, index_buffer_size_el,
      index_bytes, restart_index, prim, scratch);

   if (tid == 0)
      atomic_fetch_add(prims_generated,
                       prims_per_instance * cmd->instanceCount * view_count);
}

KERNEL(1)
panlib_update_prims_generated_query_indirect(
   global uint32_t *prims_generated, global uint32_t *draw_count_buffer,
   uint32_t max_draw_count, uint32_t cmd_stride, constant uint32_t *cmd,
   uint32_t view_count, uint32_t compact_prim__11)
{
   enum mesa_prim prim = poly_uncompact_prim(compact_prim__11);
   uint32_t draw_count = draw_count_buffer ?
      min(*draw_count_buffer, max_draw_count) : max_draw_count;

   for (uint32_t draw_id = 0; draw_id < draw_count; draw_id++) {
      /* cmd may be either VkDrawnIndirectCommand or
       * VkDrawIndexedIndirectCommand. In both cases the vertex/index count is
       * the first field, and the instance count is the second */
      uint32_t vertex_count = cmd[0];
      uint32_t instance_count = cmd[1];

      uint32_t prims_per_instance =
         u_decomposed_prims_for_vertices(prim, vertex_count);
      *prims_generated += prims_per_instance * instance_count;

      cmd = (constant uint32_t *) ((uintptr_t) cmd + cmd_stride);
   }
}

#elif PAN_ARCH == 9

static void
panlib_patch_malloc_vertex_job(global uint8_t *idvs_job,
                               uint32_t index_count,
                               int32_t base_vertex_offset,
                               uint32_t instance_offset,
                               uint32_t instance_count, uint64_t indices)
{
   /* LOCAL (Valkyrie): like the v7 helper (panlib_patch_draw), nothing to
    * draw makes it a NULL job. The type is set either way: the job is reset
    * from its template only when the batch is issued again. */
   global struct mali_job_header_packed *header =
      (global struct mali_job_header_packed *)(idvs_job +
                                               pan_section_offset(
                                                  MALLOC_VERTEX_JOB, HEADER));
   const bool is_null_job = index_count == 0 || instance_count == 0;

   pan_unpack(header, JOB_HEADER, unpacked_header);
   pan_pack(header, JOB_HEADER, cfg) {
      memcpy(&cfg, &unpacked_header, sizeof(cfg));
      cfg.type =
         is_null_job ? MALI_JOB_TYPE_NULL : MALI_JOB_TYPE_MALLOC_VERTEX;
   }

   if (is_null_job)
      return;

   global struct mali_primitive_packed *primitive =
      (global struct mali_primitive_packed *)(idvs_job +
                                              pan_section_offset(
                                                 MALLOC_VERTEX_JOB, PRIMITIVE));
   pan_unpack(primitive, PRIMITIVE, unpacked_primitive);
   pan_pack(primitive, PRIMITIVE, cfg) {
      memcpy(&cfg, &unpacked_primitive, sizeof(cfg));
      cfg.index_count = index_count;
      cfg.base_vertex_offset = base_vertex_offset;
      cfg.instance_offset = instance_offset;
   }

   global struct mali_count_packed *count =
      (global struct mali_count_packed *)(idvs_job +
                                          pan_section_offset(
                                             MALLOC_VERTEX_JOB,
                                             INSTANCE_COUNT));
   pan_unpack(count, COUNT, unpacked_count);
   pan_pack(count, COUNT, cfg) {
      cfg.count = instance_count;
   }

   if (indices) {
      global struct mali_indices_packed *indices_desc =
         (global struct mali_indices_packed *)(idvs_job +
                                               pan_section_offset(
                                                  MALLOC_VERTEX_JOB, INDICES));
      pan_unpack(indices_desc, INDICES, unpacked_indices);
      pan_pack(indices_desc, INDICES, cfg) {
         cfg.address = indices;
      }
   }
}

/* Mali applies the PRIMITIVE instance offset before the instance divisor,
 * which is wrong for divisors other than 1, so the instance offset stays 0
 * and firstInstance goes into the offset of every attribute that changes
 * with it (offset = base_offset + firstInstance * binding stride). The
 * descriptors are rewritten from base_offset, so running this more than
 * once (one helper per layer) gives the same result.
 */
static void
panlib_patch_instance_attribs(global struct mali_attribute_packed *attribs,
                              global struct libpan_draw_helper_attrib_info *infos,
                              uint32_t attribs_mask, uint32_t first_instance)
{
   for (uint32_t i = 0; i < 32; i++) {
      if (!(attribs_mask & BITFIELD_BIT(i)))
         continue;

      pan_unpack(&attribs[i], ATTRIBUTE, unpacked);
      pan_pack(&attribs[i], ATTRIBUTE, cfg) {
         memcpy(&cfg, &unpacked, sizeof(cfg));
         cfg.offset = infos[i].base_offset + first_instance * infos[i].stride;
      }
   }
}

KERNEL(1)
panlib_draw_indirect_helper(
   global VkDrawIndirectCommand *cmd, global uint8_t *idvs_job,
   global uint32_t *first_vertex_sysval,
   global uint32_t *first_instance_sysval,
   global struct mali_attribute_packed *attribs,
   global struct libpan_draw_helper_attrib_info *attrib_infos,
   global uint32_t *vertex_range_min_sysval,
   global uint32_t *vertex_range_max_sysval,
   uint32_t attribs_mask)
{
   panlib_patch_malloc_vertex_job(idvs_job, cmd->vertexCount, cmd->firstVertex,
                                  0, cmd->instanceCount, 0);
   panlib_patch_instance_attribs(attribs, attrib_infos, attribs_mask,
                                 cmd->firstInstance);

   *first_vertex_sysval = cmd->firstVertex;
   *first_instance_sysval = cmd->firstInstance;

   /* LOCAL (Valkyrie): exact vertex ID range for the vertex guard
    * (panvk_lower_vs_vertex_guard); unbounded if it wraps. */
   const uint32_t first = cmd->firstVertex, count = cmd->vertexCount;
   const uint32_t last = first + count - 1;
   const bool exact = count != 0 && last >= first;
   *vertex_range_min_sysval = exact ? first : 0;
   *vertex_range_max_sysval = exact ? last : 0xffffffffu;
}

KERNEL(1)
panlib_draw_indexed_indirect_helper(
   global VkDrawIndexedIndirectCommand *cmd, global uint8_t *idvs_job,
   uint64_t index_buffer_ptr,
   global uint32_t *first_vertex_sysval,
   global uint32_t *first_instance_sysval, uint32_t index_size,
   global struct mali_attribute_packed *attribs,
   global struct libpan_draw_helper_attrib_info *attrib_infos,
   uint32_t attribs_mask, global uint8_t *robust_indices,
   uint32_t index_count_max, uint32_t robust_index_cap)
{
   uint64_t indices =
      index_buffer_ptr + (uint64_t)cmd->firstIndex * index_size;
   uint32_t index_count = cmd->indexCount;

   /* LOCAL (Valkyrie, RP4-90): robustBufferAccess2 under PANVK_DEBUG=dxvk.
    * v9 has no index buffer size to bound the fetch: an index past the bound
    * range (index_count_max indices) must read as 0. When the draw reads
    * past it, copy its indices into robust_indices (robust_index_cap
    * indices), zeros past the range, and draw from there. Draws larger than
    * the cap are cut to it. */
   if (robust_indices &&
       (uint64_t)cmd->firstIndex + index_count > index_count_max) {
      const uint32_t n = min(index_count, robust_index_cap);
      global const uint8_t *src = (global const uint8_t *)index_buffer_ptr;
      for (uint32_t i = 0; i < n; i++) {
         const uint64_t pos = (uint64_t)cmd->firstIndex + i;
         for (uint32_t k = 0; k < index_size; k++)
            robust_indices[i * index_size + k] =
               pos < index_count_max ? src[pos * index_size + k] : 0;
      }
      indices = (uint64_t)(uintptr_t)robust_indices;
      index_count = n;
   }

   panlib_patch_malloc_vertex_job(idvs_job, index_count, cmd->vertexOffset,
                                  0, cmd->instanceCount, indices);
   panlib_patch_instance_attribs(attribs, attrib_infos, attribs_mask,
                                 cmd->firstInstance);

   *first_vertex_sysval = cmd->vertexOffset;
   *first_instance_sysval = cmd->firstInstance;
}

/* LOCAL (Valkyrie): set the grid of a compute job added as NOT_STARTED, or
 * turn it into a NULL job when the grid is empty. Grids with more than one
 * row use Y tasks (see jm_emit_gfx_cs()). */
static void
panlib_patch_compute_job(global uint8_t *job, global uint32_t *grid)
{
   const bool empty = grid[0] == 0 || grid[1] == 0 || grid[2] == 0;
   struct mali_job_header_packed job_header;

   pan_pack(&job_header, JOB_HEADER, cfg) {
      cfg.type = empty ? MALI_JOB_TYPE_NULL : MALI_JOB_TYPE_COMPUTE;
   }
   pan_merge((global struct mali_job_header_packed *)job, &job_header,
             JOB_HEADER);

   if (empty)
      return;

   global struct mali_compute_payload_packed *payload =
      (global struct mali_compute_payload_packed *)(job +
         pan_section_offset(COMPUTE_JOB, PAYLOAD));

   pan_unpack(payload, COMPUTE_PAYLOAD, unpacked);
   pan_pack(payload, COMPUTE_PAYLOAD, cfg) {
      memcpy(&cfg, &unpacked, sizeof(cfg));
      cfg.workgroup_count_x = grid[0];
      cfg.workgroup_count_y = grid[1];
      cfg.workgroup_count_z = grid[2];
      cfg.task_axis = (grid[1] > 1 || grid[2] > 1) ? MALI_TASK_AXIS_Y
                                                    : MALI_TASK_AXIS_Z;
   }
}

/* LOCAL (Valkyrie): geometry shader setup of an indirect draw on the v9 job
 * manager. libpoly's poly_gs_setup_indirect() fills the vertex/geometry
 * parameters, then this does what the CSF command stream does around it:
 * the draw parameters of the software vertex shader (sysvals, per-instance
 * attribute offsets) and the grids of its compute job and the GS job, which
 * were added as NOT_STARTED. draw is a VkDraw[Indexed]IndirectCommand. */
KERNEL(1)
panlib_jm_gs_setup_indirect(global struct poly_vertex_params *vp,
                            global struct poly_geometry_params *gp,
                            global struct poly_heap *heap,
                            constant uint32_t *draw,
                            uint64_t index_buffer,
                            uint64_t vs_outputs,
                            global uint8_t *vs_job,
                            global uint8_t *gs_job,
                            global uint8_t *count_job,
                            global uint32_t *first_vertex_sysval,
                            global uint32_t *first_instance_sysval,
                            global struct mali_attribute_packed *attribs,
                            global struct libpan_draw_helper_attrib_info *attrib_infos,
                            uint32_t attribs_mask,
                            uint32_t index_size_B,
                            uint32_t index_buffer_range_el,
                            uint32_t prim,
                            uint32_t is_prefix_summing,
                            uint32_t max_indices,
                            uint32_t shape)
{
   poly_gs_setup_indirect(index_buffer, draw, vp, gp, heap, vs_outputs,
                          index_size_B, index_buffer_range_el, prim,
                          is_prefix_summing, max_indices, shape);

   const uint32_t first_vertex = index_size_B ? draw[3] : draw[2];
   const uint32_t first_instance = index_size_B ? draw[4] : draw[3];

   *first_vertex_sysval = first_vertex;
   *first_instance_sysval = first_instance;
   panlib_patch_instance_attribs(attribs, attrib_infos, attribs_mask,
                                 first_instance);

   if (vs_job)
      panlib_patch_compute_job(vs_job, vp->grid);
   if (gs_job)
      panlib_patch_compute_job(gs_job, gp->grid);
   if (count_job)
      panlib_patch_compute_job(count_job, gp->grid);
}

/* LOCAL (Valkyrie, vertexPipelineStoresAndAtomics on v9): widen the vertex
 * guard range of an indexed draw (vs.vertex_range_min/max, set to the empty
 * range UINT32_MAX/0 on the CPU) to the min/max vertex ID the draw uses, so
 * the side effects of a vertex shader that writes memory do not run for the
 * vertex IDs IDVS shades past the draw (groups of 4). cmd is the draw's
 * VkDrawIndexedIndirectCommand (a CPU-written one for direct draws), indices
 * the start of the bound index buffer, index_count_max the number of indices
 * it holds (bounds the grid for indirect draws). Vertex IDs are index +
 * vertexOffset modulo 2^32, as the vertex shader sees them. */
KERNEL(64)
panlib_draw_index_range_helper(global VkDrawIndexedIndirectCommand *cmd,
                               uint64_t indices,
                               global atomic_uint *vertex_range_min_sysval,
                               global atomic_uint *vertex_range_max_sysval,
                               uint32_t index_bytes_log2__3,
                               uint8_t primitive_restart__2)
{
   /* Max count of values to process per thread */
   const uint32_t max_count_per_thread = 1024;

   const uint32_t index_bit_size = (1 << index_bytes_log2__3) * 8;
   const uint32_t start = cmd->firstIndex;
   const uint32_t index_count = cmd->indexCount;
   const uint32_t vertex_offset = (uint32_t)cmd->vertexOffset;

   uint32_t base_idx = cl_global_id.x * max_count_per_thread;
   if (base_idx >= index_count)
      return;

   uint32_t count = MIN2(max_count_per_thread, index_count - base_idx);
   uint32_t local_min = 0xffffffffu;
   uint32_t local_max = 0;

   switch (index_bit_size) {
#define RANGE_SEARCH_CASE(sz)                                                  \
   case sz: {                                                                  \
      global uint##sz##_t *idx = (global uint##sz##_t *)(uintptr_t)indices;              \
      for (uint32_t i = 0; i < count; i++) {                                   \
         uint32_t val = (uint32_t)idx[start + base_idx + i];                   \
         if (primitive_restart__2 && val == UINT##sz##_MAX)                    \
            continue;                                                          \
         val += vertex_offset;                                                 \
         local_min = min(local_min, val);                                      \
         local_max = max(local_max, val);                                      \
      }                                                                        \
      break;                                                                   \
   }
      RANGE_SEARCH_CASE(32)
      RANGE_SEARCH_CASE(16)
      RANGE_SEARCH_CASE(8)
#undef RANGE_SEARCH_CASE
   default:
      assert(0 && "Invalid index size");
   }

   if (local_min <= local_max) {
      atomic_fetch_min(vertex_range_min_sysval, local_min);
      atomic_fetch_max(vertex_range_max_sysval, local_max);
   }
}

/* LOCAL (Valkyrie, RP4-71): transform feedback on v9 JM. */

/* vkCmdBeginTransformFeedbackEXT: load the byte offsets of the four buffers
 * from the counter buffers given (0 = start at 0), clamped to the buffer
 * sizes so a bad counter value cannot point the stores past the buffer. */
KERNEL(1)
panlib_jm_xfb_begin(global uint32_t *offsets, uint64_t counter0,
                    uint64_t counter1, uint64_t counter2, uint64_t counter3,
                    uint32_t size0, uint32_t size1, uint32_t size2,
                    uint32_t size3)
{
   const uint64_t c[4] = {counter0, counter1, counter2, counter3};
   const uint32_t size[4] = {size0, size1, size2, size3};

   for (uint i = 0; i < 4; i++)
      offsets[i] = c[i] ? min(*(global uint32_t *)c[i], size[i]) : 0;
}

/* vkCmdEndTransformFeedbackEXT: store the byte offsets to the counter
 * buffers given. */
KERNEL(1)
panlib_jm_xfb_end(global uint32_t *offsets, uint64_t counter0,
                  uint64_t counter1, uint64_t counter2, uint64_t counter3)
{
   const uint64_t c[4] = {counter0, counter1, counter2, counter3};

   for (uint i = 0; i < 4; i++) {
      if (c[i])
         *(global uint32_t *)c[i] = offsets[i];
   }
}

/* Inclusive prefix sum of each word of the GS count buffer over the input
 * primitives. libagx_prefix_sum_geom assumes 32-wide subgroups (G77 has
 * 16); a serial loop is enough for the GS-with-dynamic-counts + XFB case. */
KERNEL(1)
panlib_jm_prefix_sum_geom(global struct poly_geometry_params *p)
{
   const uint words = p->count_buffer_stride / 4;
   global uint *buf = p->count_buffer;

   for (uint w = 0; w < words; w++) {
      uint sum = 0;
      for (uint i = 0; i < p->input_primitives; i++) {
         sum += buf[i * words + w];
         buf[i * words + w] = sum;
      }
   }
}

/* vkCmdDrawIndirectByteCountEXT: the VkDrawIndirectCommand of the draw. */
KERNEL(1)
panlib_jm_xfb_byte_count(global VkDrawIndirectCommand *out,
                         constant uint32_t *counter, uint32_t counter_offset,
                         uint32_t vertex_stride, uint32_t instance_count,
                         uint32_t first_instance)
{
   uint32_t bytes = *counter;

   out->vertexCount =
      bytes > counter_offset ? (bytes - counter_offset) / vertex_stride : 0;
   out->instanceCount = instance_count;
   out->firstVertex = 0;
   out->firstInstance = first_instance;
}

/* LOCAL (Valkyrie, RP4-71): VK_EXT_primitives_generated_query, draws
 * without a GS (libpoly's pre-GS program counts the others). Serial: the
 * counter is a plain read-modify-write, ordered against the other jobs that
 * touch it through batch->jm_xfb_last_job.
 *
 * cmd points at draw_count VkDraw(Indexed)IndirectCommand, stride apart;
 * draw_count_buffer, if set, caps the count (drawIndirectCount). With
 * index_size != 0 and restart, the indices are walked, as
 * panlib_update_prims_generated_query_restart does on v10+.
 */
KERNEL(1)
panlib_jm_pgq_draws(global uint64_t *counter, constant uint32_t *cmd,
                    uint32_t cmd_stride, uint32_t max_draw_count,
                    global uint32_t *draw_count_buffer, uint64_t index_buffer,
                    uint32_t index_buffer_size_el, uint32_t index_size,
                    uint32_t restart, uint32_t view_count, uint32_t prim)
{
   uint32_t draw_count = draw_count_buffer ?
      min(*draw_count_buffer, max_draw_count) : max_draw_count;
   uint32_t restart_index =
      index_size >= 4 ? 0xffffffffu : (1u << (index_size * 8)) - 1;
   uint64_t total = 0;

   for (uint32_t d = 0; d < draw_count; d++) {
      constant uint32_t *c =
         (constant uint32_t *)((uintptr_t)cmd + (uint64_t)d * cmd_stride);
      uint32_t count = c[0], instances = c[1];
      uint32_t prims = 0;

      if (index_size && restart) {
         uint32_t first = c[2];
         uint32_t end = first + count;
         if (first > index_buffer_size_el)
            first = index_buffer_size_el;
         if (end > index_buffer_size_el || end < first)
            end = index_buffer_size_el;

         uint32_t seg = 0;
         for (uint32_t i = first; i < end; i++) {
            uint32_t idx;
            if (index_size == 1)
               idx = ((global uint8_t *)index_buffer)[i];
            else if (index_size == 2)
               idx = ((global uint16_t *)index_buffer)[i];
            else
               idx = ((global uint32_t *)index_buffer)[i];

            if (idx == restart_index) {
               prims += u_decomposed_prims_for_vertices(prim, seg);
               seg = 0;
            } else {
               seg++;
            }
         }
         prims += u_decomposed_prims_for_vertices(prim, seg);
      } else {
         prims = u_decomposed_prims_for_vertices(prim, count);
      }

      total += (uint64_t)prims * instances;
   }

   *counter += total * view_count;
}

KERNEL(1)
panlib_jm_pgq_add(global uint64_t *counter, uint64_t value)
{
   *counter += value;
}

/* Streams counted by both an XFB stream query and a primitives generated
 * query: the pre-GS program counted into tmp[i], add it to both. */
KERNEL(1)
panlib_jm_pgq_accum(global uint64_t *tmp, global uint64_t *xfbq0,
                    global uint64_t *xfbq1, global uint64_t *xfbq2,
                    global uint64_t *xfbq3, global uint64_t *pgq0,
                    global uint64_t *pgq1, global uint64_t *pgq2,
                    global uint64_t *pgq3)
{
   global uint64_t *x[4] = {xfbq0, xfbq1, xfbq2, xfbq3};
   global uint64_t *g[4] = {pgq0, pgq1, pgq2, pgq3};

   for (uint32_t i = 0; i < 4; i++) {
      if (x[i] && g[i]) {
         *x[i] += tmp[i];
         *g[i] += tmp[i];
      }
   }
}

/* LOCAL (Valkyrie, RP4-71): drawIndirectCount on the v9 job manager, as
 * Asahi's libagx_predicate_indirect: copy the max_draw_count commands of an
 * indirect draw into a packed buffer and zero the ones at or past the count
 * (vertex/index count and instance count 0 = an empty draw). The CPU then
 * issues max_draw_count indirect draws from the copy. */
KERNEL(32)
panlib_jm_predicate_indirect(global uint32_t *out, constant uint32_t *in,
                             constant uint32_t *draw_count,
                             uint32_t max_draw_count, uint32_t stride_el,
                             uint32_t indexed__2)
{
   const uint32_t draw = cl_global_id.x;
   if (draw >= max_draw_count)
      return;

   const uint32_t words = indexed__2 ? 5 : 4;
   const bool enabled = draw < *draw_count;
   out += draw * words;
   in += draw * stride_el;

   for (uint32_t i = 0; i < words; ++i)
      out[i] = enabled ? in[i] : 0;
}

/* LOCAL (Valkyrie, RP4-71): pipeline statistics on the v9 job manager, as
 * Asahi/Honeykrisp do them: computed from the draw parameters by small
 * kernels (lower bounds, as the spec allows: restart is not taken into
 * account). Counters are the low 32 bits of the 64-bit query reports; a NULL
 * pointer means the statistic is not queried. The jobs are barriers, so the
 * non-atomic adds never overlap. */

/* Input assembly, vertex shader and (without a GS) clipping counts of
 * draw_count VkDraw[Indexed]IndirectCommands (vertex/index count and
 * instance count are the first two words of both). */
KERNEL(1)
panlib_jm_draw_stats(global uint32_t *ia_vertices,
                     global uint32_t *ia_primitives,
                     global uint32_t *vs_invocations,
                     global uint32_t *c_primitives,
                     global uint32_t *c_invocations, constant uint32_t *cmd,
                     uint32_t draw_count, uint32_t stride_el, uint32_t prim)
{
   for (uint32_t i = 0; i < draw_count; i++) {
      poly_increment_ia(ia_vertices, ia_primitives, vs_invocations,
                        c_primitives, c_invocations, cmd + i * stride_el,
                        (enum mesa_prim)prim, 0);
   }
}

/* Geometry shader counts of one GS draw, after the GS ran: invocations from
 * the unrolled input primitive count, primitives from the rasterization draw
 * (gp->draw) the GS wrote, walking its index buffer for restarts when it is
 * indexed. Clipping counts = the emitted primitives (see poly_pre_gs()). */
KERNEL(1)
panlib_jm_gs_stats(global struct poly_geometry_params *gp,
                   global uint32_t *gs_invocations,
                   global uint32_t *gs_primitives,
                   global uint32_t *c_primitives,
                   global uint32_t *c_invocations, uint64_t index_buffer,
                   uint32_t index_buffer_range_el, uint32_t invocations,
                   uint32_t mode, uint32_t indexed__2,
                   uint32_t index_bytes_log2__3)
{
   const enum mesa_prim prim = (enum mesa_prim)mode;
   const uint32_t count = gp->draw.index_count;
   uint32_t prims;

   if (indexed__2) {
      /* Serial walk: GS outputs are small (max_indices per input prim). */
      const uint32_t first = gp->draw.first_index;
      const uint32_t restart = (uint32_t)(((uint64_t)1 << (8 << index_bytes_log2__3)) - 1);
      uint32_t run = 0;
      prims = 0;
      for (uint32_t i = 0; i < count; i++) {
         const uint32_t el = first + i;
         if (el >= index_buffer_range_el)
            break;

         uint32_t idx;
         if (index_bytes_log2__3 == 0)
            idx = ((global uint8_t *)index_buffer)[el];
         else if (index_bytes_log2__3 == 1)
            idx = ((global uint16_t *)index_buffer)[el];
         else
            idx = ((global uint32_t *)index_buffer)[el];

         if (idx == restart) {
            prims += u_decomposed_prims_for_vertices(prim, run);
            run = 0;
         } else {
            run++;
         }
      }
      prims += u_decomposed_prims_for_vertices(prim, run);
   } else {
      prims = u_decomposed_prims_for_vertices(prim, count);
   }
   prims *= gp->draw.instance_count;

   if (gs_invocations)
      *gs_invocations += gp->input_primitives * invocations;
   poly_increment_counters(gs_primitives, c_primitives, c_invocations, prims);
}

/* Compute shader invocations of a dispatch: grid in workgroups. */
KERNEL(1)
panlib_jm_cs_stats(global uint32_t *cs_invocations, constant uint32_t *grid,
                   uint32_t local_size)
{
   *cs_invocations += local_size * grid[0] * grid[1] * grid[2];
}


/* LOCAL (Valkyrie, RP4-93): tessellation on the v9 job manager, after
 * Honeykrisp (libagx tessellation.cl/tessellator.cl/geometry.cl).
 *
 * Per draw: [panlib_jm_tess_setup_indirect] -> SW VS -> TCS ->
 * panlib_tess_<domain>(COUNT) -> panlib_jm_prefix_sum_tess ->
 * panlib_tess_<domain>(WITH_COUNTS) -> rasterization draw of p->out_draws.
 *
 * The tessellator kernels loop over the patches with a stride (the thread
 * count), so indirect draws need no grid patching. */
#define POLY_TESS_PREALLOC_POINTS 1
#include "poly/cl/tessellator.h"

#define PANLIB_TESS_KERNEL(name, fn)                                           \
   KERNEL(64)                                                                  \
   panlib_tess_##name(constant struct poly_tess_params *p, uint32_t stride,    \
                      enum poly_tess_mode mode__2)                             \
   {                                                                           \
      if (mode__2 == POLY_TESS_MODE_WITH_COUNTS && !p->index_buffer)          \
         return;                                                              \
      for (uint patch = cl_global_id.x; patch < p->nr_patches;               \
           patch += stride) {                                                  \
         if (mode__2 == POLY_TESS_MODE_COUNT && p->point_counts)              \
            p->point_counts[patch] = 0;                                        \
         fn(p, patch, mode__2);                                                \
      }                                                                        \
   }

PANLIB_TESS_KERNEL(isoline, poly_tess_isoline_process)
PANLIB_TESS_KERNEL(tri, poly_tess_tri_process)
PANLIB_TESS_KERNEL(quad, poly_tess_quad_process)

/* Inclusive prefix sum of the per-patch index counts (one workgroup; the
 * libagx version assumes 32-wide subgroups), then allocate the index buffer
 * and the points behind it (see poly_heap_alloc_points()) and write the
 * VkDrawIndexedIndirectCommand of the rasterization draw. The poly heap is
 * reset per batch, so its bottom also bounds what the batch's tessellation
 * draws hand to the tiler: a draw whose buffers would take the bottom past
 * heap_limit bytes (the tessellation share of the batch's tiler heap budget,
 * see jm_tess_heap_limit()) is dropped: empty draw, index_buffer 0. */
#define PANLIB_TESS_SCAN_WG 128
KERNEL(128)
panlib_jm_prefix_sum_tess(global struct poly_tess_params *p,
                          uint32_t heap_limit)
{
   local ulong partial[PANLIB_TESS_SCAN_WG];
   const uint t = cl_local_id.x;
   const uint n = p->nr_patches;
   const uint chunk = DIV_ROUND_UP(n, PANLIB_TESS_SCAN_WG);
   const uint start = min(t * chunk, n);
   const uint end = min(start + chunk, n);
   global uint32_t *counts = p->counts;

   ulong sum = 0;
   for (uint i = start; i < end; i++)
      sum += counts[i];
   partial[t] = sum;
   barrier(CLK_LOCAL_MEM_FENCE);

   if (t == 0) {
      ulong acc = 0;
      for (uint i = 0; i < PANLIB_TESS_SCAN_WG; i++) {
         ulong v = partial[i];
         partial[i] = acc;
         acc += v;
      }
   }
   barrier(CLK_LOCAL_MEM_FENCE);

   ulong acc = partial[t];
   for (uint i = start; i < end; i++) {
      acc += counts[i];
      counts[i] = (uint)acc;
   }

   if (t != PANLIB_TESS_SCAN_WG - 1)
      return;

   /* acc is the total here (the last chunk ends at n). */
   global uint32_t *desc = p->out_draws;
   /* LOCAL (Valkyrie, RP4-93): the indices asked for, dropped or not, read
    * back by the CPU (cmd_jm_tess_feedback()). */
   desc[5] = (uint)min(acc, (ulong)0xfffffffe);
   uint offs = 0;
   bool ok = n > 0 && acc > 0 && acc <= 0x3fffffff;
   if (ok) {
      /* indices, alignment, points */
      const ulong size = acc * 4 + 16 + acc * sizeof(struct poly_tess_point);
      const ulong bottom = *(volatile global uint *)&p->heap->bottom;
      ok = bottom + size + 16 <= heap_limit &&
           poly_heap_try_alloc_offs(p->heap, size, 16, &offs);
   }

   if (!ok) {
      p->index_buffer = 0;
      desc[0] = 0;
      desc[1] = 0;
      desc[2] = 0;
      desc[3] = 0;
      desc[4] = 0;
      return;
   }

   p->index_buffer = (global uint32_t *)(((uintptr_t)p->heap->base) + offs);
   desc[0] = (uint)acc; /* count */
   desc[1] = 1;         /* instance_count */
   desc[2] = offs / 4;  /* start */
   desc[3] = 0;         /* index_bias */
   desc[4] = 0;         /* start_instance */
}

/* Setup of an indirect tessellation draw: libagx_tess_setup_indirect (the
 * per-patch buffers and the SW VS output buffer in the poly heap), plus what
 * the CSF command stream does around it on Asahi: the grids of the SW VS and
 * TCS compute jobs (added NOT_STARTED), the VS draw sysvals and per-instance
 * attributes (as panlib_jm_gs_setup_indirect). draw is a
 * VkDraw[Indexed]IndirectCommand. A draw that does not fit is dropped (no
 * patches, empty jobs). */
KERNEL(1)
panlib_jm_tess_setup_indirect(global struct poly_tess_params *p,
                              global struct poly_vertex_params *vp,
                              constant uint32_t *draw,
                              uint64_t in_index_buffer,
                              global uint8_t *vs_job,
                              global uint8_t *tcs_job,
                              global uint32_t *tcs_grid,
                              global uint32_t *first_vertex_sysval,
                              global uint32_t *first_instance_sysval,
                              global struct mali_attribute_packed *attribs,
                              global struct libpan_draw_helper_attrib_info *attrib_infos,
                              uint32_t attribs_mask,
                              uint32_t in_index_size_B,
                              uint32_t in_index_buffer_range_el,
                              uint32_t tcs_patches_per_wg)
{
   uint count = draw[0], instance_count = draw[1];
   uint in_patches = count / p->input_patch_size;
   ulong unrolled = (ulong)in_patches * instance_count;

   ulong tcs_B = unrolled * p->tcs_stride_el * 4;
   ulong per_patch_B = unrolled * 4;
   ulong vb_B =
      (ulong)poly_tcs_in_size(1, vp->outputs) * count * instance_count;
   ulong alloc = tcs_B + 16 + 3 * (per_patch_B + 16) + vb_B + 16;

   uint offs = 0;
   bool ok = unrolled > 0 && unrolled < (1u << 19) &&
             (ulong)count * instance_count <= 0x3fffffff &&
             poly_heap_try_alloc_offs(p->heap, alloc, 16, &offs);
   if (!ok) {
      in_patches = 0;
      unrolled = 0;
      count = 0;
      instance_count = 0;
   }

   uintptr_t blob = ((uintptr_t)p->heap->base) + offs;
   p->tcs_buffer = (global float *)blob;
   blob = align64(blob + tcs_B, 16);
   p->coord_allocs = (global uint *)blob;
   blob = align64(blob + per_patch_B, 16);
   p->counts = (global uint32_t *)blob;
   blob = align64(blob + per_patch_B, 16);
   p->point_counts = (global uint32_t *)blob;
   blob = align64(blob + per_patch_B, 16);
   vp->output_buffer = blob;

   p->patches_per_instance = in_patches;
   p->nr_patches = (uint)unrolled;
   vp->verts_per_instance = count;

   if (in_index_size_B) {
      vp->index_buffer =
         poly_index_buffer(in_index_buffer, in_index_buffer_range_el,
                           draw[2], in_index_size_B,
                           nir_load_ro_sink_address_poly());
      vp->index_buffer_range_el =
         poly_index_buffer_range_el(in_index_buffer_range_el, draw[2]);
   }

   vp->grid[0] = count;
   vp->grid[1] = instance_count;
   vp->grid[2] = 1;
   tcs_grid[0] = DIV_ROUND_UP(in_patches, tcs_patches_per_wg);
   tcs_grid[1] = instance_count;
   tcs_grid[2] = 1;

   const uint32_t first_vertex = in_index_size_B ? draw[3] : draw[2];
   const uint32_t first_instance = in_index_size_B ? draw[4] : draw[3];
   *first_vertex_sysval = first_vertex;
   *first_instance_sysval = first_instance;
   panlib_patch_instance_attribs(attribs, attrib_infos, attribs_mask,
                                 first_instance);

   if (vs_job)
      panlib_patch_compute_job(vs_job, vp->grid);
   if (tcs_job)
      panlib_patch_compute_job(tcs_job, tcs_grid);
}

#elif PAN_ARCH < 9

struct panlib_draw_info {
   struct {
      uint32_t size;
      uint32_t offset;
   } index;

   struct {
      int32_t raw_offset;
      int32_t base;
      uint32_t count;
   } vertex;

   struct {
      int32_t base;
      uint32_t count;
   } instance;

   struct {
      global struct mali_attribute_buffer_packed *descs;
      global struct libpan_draw_helper_varying_buf_info *info;
   } varying_bufs;

   struct {
      global struct mali_attribute_buffer_packed *descs;
      global struct libpan_draw_helper_attrib_buf_info *infos;
      uint32_t valid;
   } attrib_bufs;

   struct {
      global struct mali_attribute_packed *descs;
      global struct libpan_draw_helper_attrib_info *infos;
      uint32_t valid;
   } attribs;

   global uint8_t *idvs_job;
   global uint8_t *vertex_job;
   global uint8_t *tiler_job;

   uint32_t vertex_range;
   uint32_t padded_vertex_count;
   uint8_t primitive_vertex_count;
   global uint8_t *indices;

   uint64_t position;
   uint64_t psiz;

   global struct poly_heap *heap;
};

static void
panlib_patch_draw_vertex_dcd(struct panlib_draw_info *draw)
{
   global struct mali_invocation_packed *vertex_invocation;
   global struct mali_draw_packed *vertex_dcd;

   if (draw->idvs_job != NULL) {
      vertex_invocation =
         (global struct mali_invocation_packed *)(draw->idvs_job +
                                                  pan_section_offset(
                                                     INDEXED_VERTEX_JOB,
                                                     INVOCATION));
      vertex_dcd = (global struct mali_draw_packed *)(draw->idvs_job +
                                                      pan_section_offset(
                                                         INDEXED_VERTEX_JOB,
                                                         VERTEX_DRAW));
   } else {
      vertex_invocation =
         (global struct mali_invocation_packed *)(draw->vertex_job +
                                                  pan_section_offset(
                                                     COMPUTE_JOB, INVOCATION));
      vertex_dcd = (global struct mali_draw_packed *)(draw->vertex_job +
                                                      pan_section_offset(
                                                         COMPUTE_JOB, DRAW));
   }

   /* Patch the number of invocations on the vertex job */
   pan_pack_work_groups_compute(vertex_invocation, 1, draw->vertex_range,
                                draw->instance.count, 1, 1, 1, true, false);

   /* Patch the draw descriptor */
   pan_unpack(vertex_dcd, DRAW, unpacked_vertex_dcd)
      ;
   pan_pack(vertex_dcd, DRAW, cfg) {
      memcpy(&cfg, &unpacked_vertex_dcd, sizeof(cfg));
      cfg.offset_start = draw->vertex.raw_offset;
      cfg.instance_size =
         draw->instance.count > 1 ? draw->padded_vertex_count : 1;
   }
}

static void
panlib_patch_draw_tiler_dcd(struct panlib_draw_info *draw)
{
   /* No tiler job, nothing to do here */
   if (draw->idvs_job == NULL && draw->tiler_job == NULL)
      return;

   global struct mali_draw_packed *tiler_dcd;
   global struct mali_primitive_packed *tiler_primitive;
   global struct mali_primitive_size_packed *tiler_primsz;

   if (draw->idvs_job != NULL) {
      tiler_dcd = (global struct mali_draw_packed *)(draw->idvs_job +
                                                     pan_section_offset(
                                                        INDEXED_VERTEX_JOB,
                                                        FRAGMENT_DRAW));
      tiler_primitive =
         (global struct mali_primitive_packed *)(draw->idvs_job +
                                                 pan_section_offset(
                                                    INDEXED_VERTEX_JOB,
                                                    PRIMITIVE));
      tiler_primsz =
         (global struct mali_primitive_size_packed *)(draw->idvs_job +
                                                      pan_section_offset(
                                                         INDEXED_VERTEX_JOB,
                                                         PRIMITIVE_SIZE));
   } else {
      global struct mali_invocation_packed *vertex_invocation =
         (global struct mali_invocation_packed *)(draw->vertex_job +
                                                  pan_section_offset(
                                                     COMPUTE_JOB, INVOCATION));
      global struct mali_invocation_packed *tiler_invocation =
         (global struct mali_invocation_packed *)(draw->tiler_job +
                                                  pan_section_offset(
                                                     TILER_JOB, INVOCATION));
      /* Patch the tiler job invocation if present (identical to the vertex
       * invocations) */
      memcpy(tiler_invocation, vertex_invocation, pan_size(INVOCATION));

      tiler_dcd = (global struct mali_draw_packed *)(draw->tiler_job +
                                                     pan_section_offset(
                                                        TILER_JOB, DRAW));
      tiler_primitive =
         (global struct mali_primitive_packed *)(draw->tiler_job +
                                                 pan_section_offset(TILER_JOB,
                                                                    PRIMITIVE));
      tiler_primsz =
         (global struct mali_primitive_size_packed *)(draw->tiler_job +
                                                      pan_section_offset(
                                                         TILER_JOB,
                                                         PRIMITIVE_SIZE));
   }

   /* Patch the attribute start offset */
   pan_unpack(tiler_dcd, DRAW, unpacked_tiler_dcd)
      ;
   pan_pack(tiler_dcd, DRAW, cfg) {
      memcpy(&cfg, &unpacked_tiler_dcd, sizeof(cfg));
      cfg.position = draw->position;
      cfg.offset_start = draw->vertex.raw_offset;
      cfg.instance_size =
         draw->instance.count > 1 ? draw->padded_vertex_count : 1;
      uint32_t primitives_per_instance =
         DIV_ROUND_UP(draw->padded_vertex_count, draw->primitive_vertex_count);
      cfg.instance_primitive_size =
         pan_padded_vertex_count(primitives_per_instance);
   }

   /* Patch the primitive vertex offset to take offset_start into account in
    * case of indexed draw */
   pan_unpack(tiler_primitive, PRIMITIVE, unpacked_tiler_primitive)
      ;

   pan_pack(tiler_primitive, PRIMITIVE, cfg) {
      memcpy(&cfg, &unpacked_tiler_primitive, sizeof(cfg));
      cfg.index_count = draw->vertex.count;

      if (draw->index.size) {
         cfg.indices =
            (uint64_t)draw->indices + draw->index.offset * draw->index.size;
         cfg.base_vertex_offset =
            (int64_t)draw->vertex.base - draw->vertex.raw_offset;
      }
   }

   /* In case we have a point size, we need to patch the descriptor there */
   if (unpacked_tiler_primitive.point_size_array_format !=
       MALI_POINT_SIZE_ARRAY_FORMAT_NONE) {
      pan_pack(tiler_primsz, PRIMITIVE_SIZE, cfg) {
         cfg.size_array = draw->psiz;
      }
   }
}

static void
panlib_patch_varying_bufs(struct panlib_draw_info *draw)
{
   uint32_t vertex_count = draw->padded_vertex_count * draw->instance.count;

   for (uint32_t i = 0; i < PANLIB_VARY_BUF_MAX; i++) {
      global struct mali_attribute_buffer_packed *desc =
         &draw->varying_bufs.descs[i];
      pan_unpack(desc, ATTRIBUTE_BUFFER, unpacked_desc)
         ;

      pan_pack(desc, ATTRIBUTE_BUFFER, cfg) {
         memcpy(&cfg, &unpacked_desc, sizeof(cfg));
         cfg.size = vertex_count * cfg.stride;
         cfg.pointer = (uint64_t) poly_heap_alloc(draw->heap, cfg.size, 64);

         if (i == PANLIB_VARY_BUF_POSITION)
            draw->position = cfg.pointer;
         else if (i == PANLIB_VARY_BUF_PSIZ)
            draw->psiz = cfg.pointer;
      }
   }
}

static void
panlib_patch_attrib_buf(struct panlib_draw_info *draw,
                        global struct mali_attribute_buffer_packed *desc,
                        struct libpan_draw_helper_attrib_buf_info info)
{
   uint32_t divisor = draw->padded_vertex_count * info.divisor;
   global struct mali_attribute_buffer_continuation_npot_packed *desc_ext =
      (global struct mali_attribute_buffer_continuation_npot_packed *)&desc[1];

   /* We are effectively recreating the attribute buffer descriptors. The only
    * trustworthy infos in the descriptor are the pointer and size */
   pan_unpack(desc, ATTRIBUTE_BUFFER, unpacked_desc)
      ;

   if (draw->instance.count <= 1) {
      pan_pack(desc, ATTRIBUTE_BUFFER, cfg) {
         cfg.type = MALI_ATTRIBUTE_TYPE_1D;
         cfg.stride = info.per_instance ? 0 : info.stride;
         cfg.pointer = unpacked_desc.pointer;
         cfg.size = unpacked_desc.size;
      }
   } else if (!info.per_instance) {
      pan_pack(desc, ATTRIBUTE_BUFFER, cfg) {
         cfg.type = MALI_ATTRIBUTE_TYPE_1D_MODULUS;
         cfg.divisor = draw->padded_vertex_count;
         cfg.stride = info.stride;
         cfg.pointer = unpacked_desc.pointer;
         cfg.size = unpacked_desc.size;
      }
   } else if (!divisor) {
      /* instance_divisor == 0 means all instances share the same value.
       * Make it a 1D array with a zero stride.
       */
      pan_pack(desc, ATTRIBUTE_BUFFER, cfg) {
         cfg.type = MALI_ATTRIBUTE_TYPE_1D;
         cfg.stride = 0;
         cfg.pointer = unpacked_desc.pointer;
         cfg.size = unpacked_desc.size;
      }
   } else if (util_is_power_of_two_or_zero(divisor)) {
      pan_pack(desc, ATTRIBUTE_BUFFER, cfg) {
         cfg.type = MALI_ATTRIBUTE_TYPE_1D_POT_DIVISOR;
         cfg.stride = info.stride;
         cfg.pointer = unpacked_desc.pointer;
         cfg.size = unpacked_desc.size;
         cfg.divisor_r = __builtin_ctz(divisor);
      }
   } else {
      uint32_t divisor_r = 0, divisor_e = 0;
      uint32_t divisor_d =
         pan_compute_npot_divisor(divisor, &divisor_r, &divisor_e);
      pan_pack(desc, ATTRIBUTE_BUFFER, cfg) {
         cfg.type = MALI_ATTRIBUTE_TYPE_1D_NPOT_DIVISOR;
         cfg.stride = info.stride;
         cfg.pointer = unpacked_desc.pointer;
         cfg.size = unpacked_desc.size;
         cfg.divisor_r = divisor_r;
         cfg.divisor_e = divisor_e;
      }

      pan_pack(desc_ext, ATTRIBUTE_BUFFER_CONTINUATION_NPOT, cfg) {
         cfg.type = MALI_ATTRIBUTE_TYPE_CONTINUATION;
         cfg.divisor_numerator = divisor_d;
         cfg.divisor = info.divisor;
      }

      return;
   }

   /* If the buffer extension wasn't used, memset(0) */
   for (uint32_t i = 0; i < pan_size(ATTRIBUTE_BUFFER) / 4; i++)
      desc_ext->opaque[i] = 0;
}

static void
panlib_patch_attrib(struct panlib_draw_info *draw,
                    global struct mali_attribute_packed *desc,
                    struct libpan_draw_helper_attrib_info info)
{
   /* We are effectively recreating the attribute descriptors. The only
    * trustworthy infos in the descriptor are the buffer index and format */
   pan_unpack(desc, ATTRIBUTE, unpacked_desc)
      ;

   pan_pack(desc, ATTRIBUTE, cfg) {
      cfg.buffer_index = unpacked_desc.buffer_index;
      cfg.offset = info.base_offset + draw->instance.base * info.stride;
      cfg.offset_enable = true;
      cfg.format = unpacked_desc.format;
   }
}

static void
panlib_patch_job_type_header(global struct mali_job_header_packed *desc,
                             enum mali_job_type job_type)
{
   if (desc == NULL)
      return;

   pan_unpack(desc, JOB_HEADER, unpacked_desc)
      ;

   pan_pack(desc, JOB_HEADER, cfg) {
      memcpy(&cfg, &unpacked_desc, sizeof(cfg));
      cfg.type = job_type;
   }
}

static void
panlib_patch_draw(struct panlib_draw_info *draw)
{
   /* First of all, we need to ensure each jobs have the proper header */
   bool is_null_job = draw->vertex_range == 0 || draw->instance.count == 0;

   if (draw->idvs_job != NULL) {
      panlib_patch_job_type_header(
         (global struct mali_job_header_packed *)draw->idvs_job,
         is_null_job ? MALI_JOB_TYPE_NULL : MALI_JOB_TYPE_INDEXED_VERTEX);
   } else {
      panlib_patch_job_type_header(
         (global struct mali_job_header_packed *)draw->vertex_job,
         is_null_job ? MALI_JOB_TYPE_NULL : MALI_JOB_TYPE_VERTEX);
      panlib_patch_job_type_header(
         (global struct mali_job_header_packed *)draw->tiler_job,
         is_null_job ? MALI_JOB_TYPE_NULL : MALI_JOB_TYPE_TILER);
   }

   /* In case there is nothing to draw, let's just bail out. */
   if (is_null_job)
      return;

   /* Next we patch varying buffer descriptors and collect position and point
    * size varying addresses */
   panlib_patch_varying_bufs(draw);

   /* Patch the vertex draw and invocation descriptors */
   panlib_patch_draw_vertex_dcd(draw);

   /* Patch the tiler descriptors if present */
   panlib_patch_draw_tiler_dcd(draw);

   /* Finally, patch attribute descriptors */
   uint32_t num_vbs = util_last_bit(draw->attrib_bufs.valid);
   for (uint32_t i = 0; i < num_vbs; i++) {
      if (draw->attrib_bufs.valid & BITFIELD_BIT(i))
         panlib_patch_attrib_buf(draw, &draw->attrib_bufs.descs[i * 2],
                                 draw->attrib_bufs.infos[i]);
   }

   uint32_t num_vs_attribs = util_last_bit(draw->attribs.valid);
   for (uint32_t i = 0; i < num_vs_attribs; i++) {
      if (draw->attribs.valid & BITFIELD_BIT(i))
         panlib_patch_attrib(draw, &draw->attribs.descs[i],
                             draw->attribs.infos[i]);
   }
}

static uint32_t
padded_vertex_count(uint32_t vertex_count, uint32_t instance_count, bool idvs)
{
   if (instance_count == 1)
      return vertex_count;

   /* Index-Driven Vertex Shading requires different instances to
    * have different cache lines for position results. Each vertex
    * position is 16 bytes and the Mali cache line is 64 bytes, so
    * the instance count must be aligned to 4 vertices.
    */
   if (idvs)
      vertex_count = ALIGN_POT(vertex_count, 4);

   return pan_padded_vertex_count(vertex_count);
}

/* Argument ordering choosen to avoid any padding */

KERNEL(1)
panlib_draw_indirect_helper(
   global VkDrawIndirectCommand *cmd,
   global struct poly_heap *heap,
   global struct mali_attribute_buffer_packed *varying_bufs_descs,
   global struct mali_attribute_buffer_packed *attrib_bufs_descs,
   global struct libpan_draw_helper_attrib_buf_info *attrib_bufs_infos,
   uint32_t attrib_bufs_valid, uint32_t attribs_valid,
   global struct mali_attribute_packed *attribs_descs,
   global struct libpan_draw_helper_attrib_info *attribs_infos,
   global uint32_t *first_vertex_sysval, global uint32_t *first_instance_sysval,
   global uint32_t *raw_vertex_offset_sysval, global uint8_t *idvs_job,
   global uint8_t *vertex_job, global uint8_t *tiler_job,
   uint32_t primitive_vertex_count)
{
   const uint32_t vertex_count = cmd->vertexCount;
   const uint32_t instance_count = cmd->instanceCount;
   const uint32_t first_vertex = cmd->firstVertex;
   const uint32_t first_instance = cmd->firstInstance;

   struct panlib_draw_info draw = {
      .idvs_job = idvs_job,
      .vertex_job = vertex_job,
      .tiler_job = tiler_job,

      .vertex.base = first_vertex,
      .vertex.raw_offset = first_vertex,
      .vertex.count = vertex_count,
      .instance.base = first_instance,
      .instance.count = instance_count,

      .varying_bufs.descs = varying_bufs_descs,

      .attrib_bufs.descs = attrib_bufs_descs,
      .attrib_bufs.infos = attrib_bufs_infos,
      .attrib_bufs.valid = attrib_bufs_valid,

      .attribs.descs = attribs_descs,
      .attribs.infos = attribs_infos,
      .attribs.valid = attribs_valid,

      .vertex_range = vertex_count,
      .padded_vertex_count =
         padded_vertex_count(vertex_count, instance_count, idvs_job != NULL),
      .primitive_vertex_count = primitive_vertex_count,

      .heap = heap,
   };

   panlib_patch_draw(&draw);

   *first_vertex_sysval = draw.vertex.base;
   *first_instance_sysval = draw.instance.base;
   *raw_vertex_offset_sysval = draw.vertex.raw_offset;
}

KERNEL(1)
panlib_draw_indexed_indirect_helper(
   global VkDrawIndexedIndirectCommand *cmd, global uint8_t *index_buffer_ptr,
   global struct libpan_draw_helper_index_min_max_result *index_min_max_res,
   uint32_t index_size, uint32_t primitive_vertex_count,
   uint32_t attrib_bufs_valid, uint32_t attribs_valid,
   global struct poly_heap *heap,
   global struct mali_attribute_buffer_packed *varying_bufs_descs,
   global struct mali_attribute_buffer_packed *attrib_bufs_descs,
   global struct libpan_draw_helper_attrib_buf_info *attrib_bufs_infos,
   global struct mali_attribute_packed *attribs_descs,
   global struct libpan_draw_helper_attrib_info *attribs_infos,
   global uint32_t *first_vertex_sysval, global uint32_t *first_instance_sysval,
   global uint32_t *raw_vertex_offset_sysval, global uint8_t *idvs_job,
   global uint8_t *vertex_job, global uint8_t *tiler_job)
{
   const uint32_t index_count = cmd->indexCount;
   const uint32_t first_index = cmd->firstIndex;
   const uint32_t first_instance = cmd->firstInstance;
   const uint32_t instance_count = cmd->instanceCount;
   const int32_t vertex_offset = cmd->vertexOffset;
   const uint32_t min_vertex = index_min_max_res->min;
   const uint32_t max_vertex = index_min_max_res->max;
   const uint32_t vertex_range = max_vertex - min_vertex + 1;

   struct panlib_draw_info draw = {
      .idvs_job = idvs_job,
      .vertex_job = vertex_job,
      .tiler_job = tiler_job,

      .index.size = index_size,
      .index.offset = first_index,
      .vertex.base = vertex_offset,
      .vertex.raw_offset = min_vertex + vertex_offset,
      .vertex.count = index_count,
      .instance.base = first_instance,
      .instance.count = instance_count,

      .varying_bufs.descs = varying_bufs_descs,

      .attrib_bufs.descs = attrib_bufs_descs,
      .attrib_bufs.infos = attrib_bufs_infos,
      .attrib_bufs.valid = attrib_bufs_valid,

      .attribs.descs = attribs_descs,
      .attribs.infos = attribs_infos,
      .attribs.valid = attribs_valid,

      .vertex_range = vertex_range,
      .padded_vertex_count =
         padded_vertex_count(vertex_range, instance_count, idvs_job != NULL),
      .primitive_vertex_count = primitive_vertex_count,
      .indices = index_buffer_ptr,

      .heap = heap,
   };

   panlib_patch_draw(&draw);

   *first_vertex_sysval = draw.vertex.base;
   *first_instance_sysval = draw.instance.base;
   *raw_vertex_offset_sysval = draw.vertex.raw_offset;
}

KERNEL(64)
panlib_draw_index_minmax_search_helper(global uint8_t *index_buffer_ptr,
                                       global VkDrawIndexedIndirectCommand *cmd,
                                       global atomic_uint *min_ptr,
                                       global atomic_uint *max_ptr,
                                       uint32_t index_bytes_log2__3,
                                       uint8_t primitive_restart__2)
{
   /* Max count of values to process per thread */
   const uint32_t max_count_per_thread = 1024;

   const uint32_t index_bit_size = (1 << index_bytes_log2__3) * 8;
   const uint32_t start = cmd->firstIndex;
   const uint32_t index_count = cmd->indexCount;

   uint32_t base_idx = cl_global_id.x * max_count_per_thread;

   /* If the thread is out of range, bail out */
   if (base_idx >= index_count)
      return;

   /* Compute expected max iteration to do in this thread */
   uint32_t count = MIN2(max_count_per_thread, index_count - base_idx);

   /* Sanity check so nothing weird will happen */
   assert(base_idx + count <= index_count);

   uint32_t local_min = ((uint64_t)1 << index_bit_size) - 1;
   uint32_t local_max = 0;

   switch (index_bit_size) {
#define MINMAX_SEARCH_CASE(sz)                                                 \
   case sz: {                                                                  \
      global uint##sz##_t *indices = (global uint##sz##_t *)index_buffer_ptr;  \
      for (uint32_t i = 0; i < count; i++) {                                   \
         uint32_t val = (uint32_t)indices[start + base_idx + i];               \
         if (primitive_restart__2 && val == UINT##sz##_MAX)                    \
            continue;                                                          \
         local_min = min(local_min, val);                                      \
         local_max = max(local_max, val);                                      \
      }                                                                        \
      break;                                                                   \
   }
      MINMAX_SEARCH_CASE(32)
      MINMAX_SEARCH_CASE(16)
      MINMAX_SEARCH_CASE(8)
#undef MINMAX_SEARCH_CASE
   default:
      assert(0 && "Invalid index size");
   }

   atomic_fetch_min(min_ptr, local_min);
   atomic_fetch_max(max_ptr, local_max);
}
#endif
