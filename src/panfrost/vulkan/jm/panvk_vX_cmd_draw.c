/*
 * Copyright © 2024 Collabora Ltd.
 * Copyright © 2026 NXP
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
#include "panvk_cmd_meta.h"
#include "panvk_cmd_precomp.h"
#include "panvk_device.h"
#include "panvk_device_memory.h"
#include "panvk_entrypoints.h"
#include "panvk_image.h"
#include "panvk_image_view.h"
#include "panvk_instance.h"
#include "panvk_meta.h"
#include "panvk_priv_bo.h"
#include "panvk_shader.h"

#include "draw_helper.h"
#include "poly/geometry.h"
#include "pan_desc.h"
#include "pan_earlyzs.h"
#include "pan_encoder.h"
#include "pan_format.h"
#include "pan_jc.h"
#include "pan_props.h"
#include "pan_shader.h"

#include "vk_format.h"
#include "vk_meta.h"
#include "vk_pipeline_layout.h"

struct panvk_draw_data {
   struct panvk_draw_info info;
   bool cpu_index_bounds;
   unsigned vertex_range;
   unsigned padded_vertex_count;
#if PAN_ARCH < 9
   struct mali_invocation_packed invocation;
#endif
   struct {
      uint64_t varyings;
      uint64_t attributes;
      uint64_t attribute_bufs;
   } vs;
   struct {
      uint64_t rsd;
      uint64_t varyings;
   } fs;
   uint64_t varying_bufs;
   uint64_t position;
#if PAN_ARCH == 9
   /* LOCAL (Valkyrie, RP4-71 M2): the views this copy of a multiview draw is
    * issued for (jm_gs_per_view()), 0 = every view of render.view_mask. */
   uint32_t jm_views;

   /* LOCAL (Valkyrie, RP4-71): a job of jm_first_dep_batch the draw must
    * wait on (the vkCmdDrawIndirectByteCountEXT kernel), 0 = none. */
   unsigned jm_first_dep;
   struct panvk_batch *jm_first_dep_batch;

   /* LOCAL (Valkyrie, RP4-72): poly heap bytes this GS draw allocates (an
    * estimate), charged to the batch by prepare_draw(). */
   uint64_t jm_poly_est;
   /* Output: the batch jm_draw_indirect() put the draw in. */
   struct panvk_batch *jm_batch;

   /* LOCAL (Valkyrie, RP4-93): the batch whose poly heap holds this GS
    * draw's input (the tessellator output), NULL = none. */
   struct panvk_batch *jm_poly_batch;

   /* LOCAL (Valkyrie, RP4-72): with a GS bound, the vertex invocations of
    * its rasterization draw, which prepare_draw() charges to the batch's
    * tiler heap budget instead of the API draw's (0 = nothing to charge). */
   uint64_t jm_rast_vertices;

   /* LOCAL (Valkyrie, RP4-93): estimated indices of a direct tessellation
    * draw, charged to the batch by prepare_draw() (0 = none). */
   uint64_t jm_tess_idx_est;
#endif
   union {
      uint64_t psiz;
      float line_width;
   };
   uint64_t tls;
   uint64_t fb;
   const struct pan_tiler_context *tiler_ctx;
   uint64_t viewport;
   struct {
      struct pan_ptr vertex_copy_desc;
      struct pan_ptr frag_copy_desc;
      union {
         struct {
            struct pan_ptr vertex;
            struct pan_ptr tiler;
         };
         struct pan_ptr idvs;
      };
   } jobs;
   struct {
      uint64_t attribs;
      uint64_t attrib_bufs;
   } indirect_info;
};

/* The views a draw is issued for (see panvk_draw_data::jm_views). */
static uint32_t
draw_view_mask(const struct panvk_cmd_buffer *cmdbuf,
               const struct panvk_draw_data *draw)
{
#if PAN_ARCH == 9
   if (draw->jm_views)
      return draw->jm_views;
#endif
   return cmdbuf->state.gfx.render.view_mask;
}

#if PAN_ARCH == 9
/* LOCAL (Valkyrie, RP4-93): the domain info of the bound TCS/TES. */
static struct panvk_tess_info
jm_tess_info(const struct panvk_cmd_buffer *cmdbuf)
{
   const struct panvk_shader *tes = cmdbuf->state.gfx.tes.shader;
   const struct panvk_shader *tcs = cmdbuf->state.gfx.tcs.shader;
   struct panvk_tess_info none = {0};

   return panvk_tess_info_merge(tes ? tes->tess_info : none,
                                tcs ? tcs->tess_info : none);
}

static enum mesa_prim
jm_tess_prim(struct panvk_tess_info info)
{
   if (info.points)
      return MESA_PRIM_POINTS;
   if (info.mode == TESS_PRIMITIVE_ISOLINES)
      return MESA_PRIM_LINES;
   return MESA_PRIM_TRIANGLES;
}
#endif

static bool
is_indirect_draw(const struct panvk_draw_data *draw)
{
   return draw->info.indirect.buffer_dev_addr != 0 ||
          (draw->info.index.index_size != 0 && !draw->cpu_index_bounds);
}

static bool
has_depth_att(struct panvk_cmd_buffer *cmdbuf)
{
   return (cmdbuf->state.gfx.render.bound_attachments &
           MESA_VK_RP_ATTACHMENT_DEPTH_BIT) != 0;
}

static bool
has_stencil_att(struct panvk_cmd_buffer *cmdbuf)
{
   return (cmdbuf->state.gfx.render.bound_attachments &
           MESA_VK_RP_ATTACHMENT_STENCIL_BIT) != 0;
}

static bool
writes_depth(struct panvk_cmd_buffer *cmdbuf)
{
   const struct vk_depth_stencil_state *ds =
      &cmdbuf->vk.dynamic_graphics_state.ds;

   return has_depth_att(cmdbuf) && ds->depth.test_enable &&
          ds->depth.write_enable && ds->depth.compare_op != VK_COMPARE_OP_NEVER;
}

static bool
writes_stencil(struct panvk_cmd_buffer *cmdbuf)
{
   const struct vk_depth_stencil_state *ds =
      &cmdbuf->vk.dynamic_graphics_state.ds;

   return has_stencil_att(cmdbuf) && ds->stencil.test_enable &&
          ((ds->stencil.front.write_mask &&
            (ds->stencil.front.op.fail != VK_STENCIL_OP_KEEP ||
             ds->stencil.front.op.pass != VK_STENCIL_OP_KEEP ||
             ds->stencil.front.op.depth_fail != VK_STENCIL_OP_KEEP)) ||
           (ds->stencil.back.write_mask &&
            (ds->stencil.back.op.fail != VK_STENCIL_OP_KEEP ||
             ds->stencil.back.op.pass != VK_STENCIL_OP_KEEP ||
             ds->stencil.back.op.depth_fail != VK_STENCIL_OP_KEEP)));
}

static bool
ds_test_always_passes(struct panvk_cmd_buffer *cmdbuf)
{
   const struct vk_depth_stencil_state *ds =
      &cmdbuf->vk.dynamic_graphics_state.ds;

   if (!has_depth_att(cmdbuf))
      return true;

   if (ds->depth.test_enable && ds->depth.compare_op != VK_COMPARE_OP_ALWAYS)
      return false;

   if (ds->stencil.test_enable &&
       (ds->stencil.front.op.compare != VK_COMPARE_OP_ALWAYS ||
        ds->stencil.back.op.compare != VK_COMPARE_OP_ALWAYS))
      return false;

   return true;
}

static inline enum mali_func
translate_compare_func(VkCompareOp comp)
{
   STATIC_ASSERT(VK_COMPARE_OP_NEVER == (VkCompareOp)MALI_FUNC_NEVER);
   STATIC_ASSERT(VK_COMPARE_OP_LESS == (VkCompareOp)MALI_FUNC_LESS);
   STATIC_ASSERT(VK_COMPARE_OP_EQUAL == (VkCompareOp)MALI_FUNC_EQUAL);
   STATIC_ASSERT(VK_COMPARE_OP_LESS_OR_EQUAL == (VkCompareOp)MALI_FUNC_LEQUAL);
   STATIC_ASSERT(VK_COMPARE_OP_GREATER == (VkCompareOp)MALI_FUNC_GREATER);
   STATIC_ASSERT(VK_COMPARE_OP_NOT_EQUAL == (VkCompareOp)MALI_FUNC_NOT_EQUAL);
   STATIC_ASSERT(VK_COMPARE_OP_GREATER_OR_EQUAL ==
                 (VkCompareOp)MALI_FUNC_GEQUAL);
   STATIC_ASSERT(VK_COMPARE_OP_ALWAYS == (VkCompareOp)MALI_FUNC_ALWAYS);

   return (enum mali_func)comp;
}

static enum mali_stencil_op
translate_stencil_op(VkStencilOp in)
{
   switch (in) {
   case VK_STENCIL_OP_KEEP:
      return MALI_STENCIL_OP_KEEP;
   case VK_STENCIL_OP_ZERO:
      return MALI_STENCIL_OP_ZERO;
   case VK_STENCIL_OP_REPLACE:
      return MALI_STENCIL_OP_REPLACE;
   case VK_STENCIL_OP_INCREMENT_AND_CLAMP:
      return MALI_STENCIL_OP_INCR_SAT;
   case VK_STENCIL_OP_DECREMENT_AND_CLAMP:
      return MALI_STENCIL_OP_DECR_SAT;
   case VK_STENCIL_OP_INCREMENT_AND_WRAP:
      return MALI_STENCIL_OP_INCR_WRAP;
   case VK_STENCIL_OP_DECREMENT_AND_WRAP:
      return MALI_STENCIL_OP_DECR_WRAP;
   case VK_STENCIL_OP_INVERT:
      return MALI_STENCIL_OP_INVERT;
   default:
      UNREACHABLE("Invalid stencil op");
   }
}

#if PAN_ARCH == 9
static void
prepare_vi(struct panvk_cmd_buffer *cmdbuf)
{
   /* The mask depends on the binding strides too (dynamic strides set by
    * vkCmdBindVertexBuffers2 may go from 0 to non-zero without VI changing). */
   if (!dyn_gfx_state_dirty(cmdbuf, VI) &&
       !dyn_gfx_state_dirty(cmdbuf, VI_BINDINGS_VALID) &&
       !dyn_gfx_state_dirty(cmdbuf, VI_BINDING_STRIDES))
      return;

   const struct vk_dynamic_graphics_state *dyns =
      &cmdbuf->vk.dynamic_graphics_state;
   const struct vk_vertex_input_state *vi = dyns->vi;

   cmdbuf->state.gfx.vi.attribs_changing_on_base_instance = 0;
   u_foreach_bit(i, vi->attributes_valid) {
      const struct vk_vertex_binding_state *binding =
         &vi->bindings[vi->attributes[i].binding];
      const uint32_t stride =
         dyns->vi_binding_strides[vi->attributes[i].binding];

      if (binding->input_rate == VK_VERTEX_INPUT_RATE_INSTANCE && stride != 0) {
         cmdbuf->state.gfx.vi.attribs_changing_on_base_instance |=
            BITFIELD_BIT(i);
      }
   }
}

static void
emit_vs_attrib(struct panvk_cmd_buffer *cmdbuf, uint32_t attrib_idx,
               uint32_t vb_desc_offset, struct mali_attribute_packed *desc)
{
   const struct vk_dynamic_graphics_state *dyns =
      &cmdbuf->vk.dynamic_graphics_state;
   const struct vk_vertex_input_state *vi = dyns->vi;
   const struct vk_vertex_attribute_state *attrib_info =
      &vi->attributes[attrib_idx];
   const struct vk_vertex_binding_state *buf_info =
      &vi->bindings[attrib_info->binding];
   const uint32_t stride = dyns->vi_binding_strides[attrib_info->binding];
   bool per_instance = buf_info->input_rate == VK_VERTEX_INPUT_RATE_INSTANCE;
   enum pipe_format f = vk_format_to_pipe_format(attrib_info->format);
   unsigned buf_idx = vb_desc_offset + attrib_info->binding;

   pan_pack(desc, ATTRIBUTE, cfg) {
      cfg.offset = attrib_info->offset;

      /* The hardware instance offset is left at zero (see
       * panvk_emit_tiler_primitive()): Mali applies it before the instance
       * divisor, so firstInstance is added here as firstInstance * stride, as
       * the CSF backend does. Indirect draws get it from the draw helper.
       */
      if (per_instance)
         cfg.offset += cmdbuf->state.gfx.vi.base_instance * stride;

      cfg.format = GENX(pan_format_from_pipe_format)(f)->hw;
      cfg.table = 0;
      cfg.buffer_index = buf_idx;
      cfg.stride = stride;
      if (!per_instance) {
         cfg.attribute_type = MALI_ATTRIBUTE_TYPE_1D;
         cfg.frequency = MALI_ATTRIBUTE_FREQUENCY_VERTEX;
         cfg.offset_enable = true;
      } else if (buf_info->divisor == 1) {
         cfg.attribute_type = MALI_ATTRIBUTE_TYPE_1D;
         cfg.frequency = MALI_ATTRIBUTE_FREQUENCY_INSTANCE;
      } else if (buf_info->divisor == 0) {
         cfg.attribute_type = MALI_ATTRIBUTE_TYPE_1D;
         cfg.frequency = MALI_ATTRIBUTE_FREQUENCY_INSTANCE;
         cfg.stride = 0;
      } else if (util_is_power_of_two_or_zero(buf_info->divisor)) {
         cfg.attribute_type = MALI_ATTRIBUTE_TYPE_1D_POT_DIVISOR;
         cfg.frequency = MALI_ATTRIBUTE_FREQUENCY_INSTANCE;
         cfg.divisor_r = __builtin_ctz(buf_info->divisor);
      } else {
         cfg.attribute_type = MALI_ATTRIBUTE_TYPE_1D_NPOT_DIVISOR;
         cfg.frequency = MALI_ATTRIBUTE_FREQUENCY_INSTANCE;
         cfg.divisor_d = pan_compute_npot_divisor(
            buf_info->divisor, &cfg.divisor_r, &cfg.divisor_e);
      }
   }
}

static VkResult
prepare_vs_driver_set(struct panvk_cmd_buffer *cmdbuf)
{
   const struct panvk_shader_desc_info *vs_desc_info =
      &cmdbuf->state.gfx.vs.shader->desc_info;
   struct panvk_shader_desc_state *vs_desc_state = &cmdbuf->state.gfx.vs.desc;
   const struct vk_dynamic_graphics_state *dyns =
      &cmdbuf->vk.dynamic_graphics_state;
   const struct vk_vertex_input_state *vi = dyns->vi;

   uint32_t vb_count = 0;
   u_foreach_bit(i, vi->attributes_valid)
      vb_count = MAX2(vi->attributes[i].binding + 1, vb_count);

   uint32_t vb_offset = vs_desc_info->dyn_bufs.count + MAX_VS_ATTRIBS + 1;
   uint32_t desc_count = vb_offset + vb_count;

   const struct panvk_descriptor_state *desc_state =
      &cmdbuf->state.gfx.desc_state;
   struct pan_ptr driver_set = panvk_cmd_alloc_dev_mem(
      cmdbuf, desc, desc_count * PANVK_DESCRIPTOR_SIZE, PANVK_DESCRIPTOR_SIZE);
   struct panvk_opaque_desc *descs = driver_set.cpu;

   if (!driver_set.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   for (uint32_t i = 0; i < MAX_VS_ATTRIBS; i++) {
      if (vi->attributes_valid & BITFIELD_BIT(i)) {
         emit_vs_attrib(cmdbuf, i, vb_offset,
                        (struct mali_attribute_packed *)(&descs[i]));
      } else {
         pan_cast_and_pack(&descs[i], ATTRIBUTE, cfg) {
            cfg.table = 17;
            cfg.format = (MALI_R16F << 12) | MALI_RGB_COMPONENT_ORDER_RGBA;
         }
      }
   }

   pan_cast_and_pack(&descs[MAX_VS_ATTRIBS], SAMPLER, cfg) {
      cfg.clamp_integer_array_indices = false;
   }

   panvk_per_arch(cmd_fill_dyn_bufs)(
      desc_state, vs_desc_info,
      (struct mali_buffer_packed *)(&descs[MAX_VS_ATTRIBS + 1]));

   for (uint32_t i = 0; i < vb_count; i++) {
      const struct panvk_attrib_buf *vb = &cmdbuf->state.gfx.vb.bufs[i];
      const bool nulldesc = (vb->address == 0 && vb->size == 0);

      if ((vi->bindings_valid & BITFIELD_BIT(i)) && !nulldesc) {
         pan_cast_and_pack(&descs[vb_offset + i], BUFFER, cfg) {
            cfg.address = vb->address;
            cfg.size = vb->size;
         }
      } else {
         pan_cast_and_pack(&descs[vb_offset + i], NULL_DESCRIPTOR, cfg)
            ;
      }
   }

   vs_desc_state->driver_set.dev_addr = driver_set.gpu;
   vs_desc_state->driver_set.size = desc_count * PANVK_DESCRIPTOR_SIZE;
   gfx_state_set_dirty(cmdbuf, DESC_STATE);
   return VK_SUCCESS;
}

static bool
vs_desc_dirty(struct panvk_cmd_buffer *cmdbuf)
{
   return dyn_gfx_state_dirty(cmdbuf, VI) ||
          dyn_gfx_state_dirty(cmdbuf, VI_BINDINGS_VALID) ||
          dyn_gfx_state_dirty(cmdbuf, VI_BINDING_STRIDES) ||
          gfx_state_dirty(cmdbuf, VB) || gfx_state_dirty(cmdbuf, VS) ||
          gfx_state_dirty(cmdbuf, DESC_STATE) ||
          (cmdbuf->state.gfx.vi.attribs_changing_on_base_instance &&
           gfx_state_dirty(cmdbuf, BASE_INSTANCE));
}

static void
emit_varying_descs(const struct panvk_cmd_buffer *cmdbuf,
                   struct mali_attribute_packed *descs)
{
   const struct panvk_shader_variant *vs =
      get_hw_vs(cmdbuf);
   const struct panvk_shader_variant *fs =
      panvk_shader_only_variant(get_fs(cmdbuf));

   const struct pan_varying_layout *vs_layout = &vs->info.varyings.formats;
   const struct pan_varying_layout *fs_format = &fs->info.varyings.formats;
   pan_varying_layout_require_layout(vs_layout);
   pan_varying_layout_require_format(fs_format);

   for (uint32_t i = 0; i < fs_format->count; i++) {
      const struct pan_varying_slot *fs_slot =
         pan_varying_layout_slot_at(fs_format, i);

      if (!fs_slot || fs_slot->section != PAN_VARYING_SECTION_GENERIC)
         continue;

      unsigned offset = 0;
      enum pipe_format format = PIPE_FORMAT_NONE;

      const struct pan_varying_slot *vs_slot =
         pan_varying_layout_find_slot(vs_layout, fs_slot->location);
      if (vs_slot) {
         nir_alu_type base_type = nir_alu_type_get_base_type(fs_slot->alu_type);
         nir_alu_type bit_size = nir_alu_type_get_type_size(vs_slot->alu_type);

         offset = vs_slot->offset;
         format = pan_varying_format(base_type | bit_size, vs_slot->ncomps);
      }

      pan_pack(&descs[i], ATTRIBUTE, cfg) {
         cfg.attribute_type = MALI_ATTRIBUTE_TYPE_VERTEX_PACKET;
         cfg.offset_enable = false;
         /* LOCAL (Valkyrie, RP4-90): an FS input the VS does not write
          * reads as 0 (the clip/cull distance discards rely on it). */
         cfg.format = vs_slot
            ? GENX(pan_format_from_pipe_format)(format)->hw
            : (MALI_CONSTANT << 12) | MALI_RGB_COMPONENT_ORDER_0000;
         cfg.table = 61;
         cfg.frequency = MALI_ATTRIBUTE_FREQUENCY_VERTEX;
         cfg.offset = 1024 + offset;
         cfg.buffer_index = 0;
         cfg.attribute_stride = vs_layout->generic_size_B;
         cfg.packet_stride = vs_layout->generic_size_B + 16;
      }
   }
}

static VkResult
prepare_fs_driver_set(struct panvk_cmd_buffer *cmdbuf)
{
   const struct panvk_shader_desc_info *fs_desc_info =
      &cmdbuf->state.gfx.fs.shader->desc_info;
   struct panvk_shader_desc_state *fs_desc_state = &cmdbuf->state.gfx.fs.desc;
   const struct panvk_descriptor_state *desc_state =
      &cmdbuf->state.gfx.desc_state;
   const uint32_t desc_count =
      fs_desc_info->fs_varying_attr_desc_count +
      fs_desc_info->dyn_bufs.count + 1;
   struct pan_ptr driver_set = panvk_cmd_alloc_dev_mem(
      cmdbuf, desc, desc_count * PANVK_DESCRIPTOR_SIZE, PANVK_DESCRIPTOR_SIZE);
   struct panvk_opaque_desc *descs = driver_set.cpu;

   if (desc_count && !driver_set.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   if (fs_desc_info->fs_varying_attr_desc_count > 0)
      emit_varying_descs(cmdbuf, (struct mali_attribute_packed *)(&descs[0]));

   const uint32_t sampler_idx = fs_desc_info->fs_varying_attr_desc_count;
   pan_cast_and_pack(&descs[sampler_idx], SAMPLER, cfg) {
      cfg.clamp_integer_array_indices = false;
   }

   panvk_per_arch(cmd_fill_dyn_bufs)(
      desc_state, fs_desc_info,
      (struct mali_buffer_packed *)(&descs[sampler_idx + 1]));

   fs_desc_state->driver_set.dev_addr = driver_set.gpu;
   fs_desc_state->driver_set.size = desc_count * PANVK_DESCRIPTOR_SIZE;
   gfx_state_set_dirty(cmdbuf, DESC_STATE);
   return VK_SUCCESS;
}

static VkResult
prepare_vp(struct panvk_cmd_buffer *cmdbuf)
{
   if (dyn_gfx_state_dirty(cmdbuf, VP_VIEWPORTS) ||
       dyn_gfx_state_dirty(cmdbuf, VP_SCISSORS)) {
      /* LOCAL (Valkyrie, RP4-90): multiViewport, see jm_vp. */
      const VkViewport *viewport =
         &cmdbuf->vk.dynamic_graphics_state.vp.viewports[cmdbuf->state.gfx.jm_vp];
      const VkRect2D *scissor =
         &cmdbuf->vk.dynamic_graphics_state.vp.scissors[cmdbuf->state.gfx.jm_vp];

      pan_pack(&cmdbuf->state.gfx.scissor, SCISSOR, cfg) {
         assert(viewport->width >= 0);
         int minx = (int)viewport->x;
         int maxx = (int)(viewport->x + viewport->width);

         int miny =
            MIN2((int)viewport->y, (int)(viewport->y + viewport->height));
         int maxy =
            MAX2((int)viewport->y, (int)(viewport->y + viewport->height));

         assert(scissor->offset.x >= 0 && scissor->offset.y >= 0);
         minx = MAX2(scissor->offset.x, minx);
         miny = MAX2(scissor->offset.y, miny);
         maxx = MIN2(scissor->offset.x + scissor->extent.width, maxx);
         maxy = MIN2(scissor->offset.y + scissor->extent.height, maxy);

         maxx = maxx > minx ? maxx - 1 : maxx;
         maxy = maxy > miny ? maxy - 1 : maxy;

         cfg.scissor_minimum_x = CLAMP(minx, 0, UINT16_MAX);
         cfg.scissor_minimum_y = CLAMP(miny, 0, UINT16_MAX);
         cfg.scissor_maximum_x = CLAMP(maxx, 0, UINT16_MAX);
         cfg.scissor_maximum_y = CLAMP(maxy, 0, UINT16_MAX);
      }
   }

   if (dyn_gfx_state_dirty(cmdbuf, VP_VIEWPORTS) ||
       dyn_gfx_state_dirty(cmdbuf, VP_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE) ||
       dyn_gfx_state_dirty(cmdbuf, RS_DEPTH_CLIP_ENABLE) ||
       dyn_gfx_state_dirty(cmdbuf, RS_DEPTH_CLAMP_ENABLE) ||
       dyn_gfx_state_dirty(cmdbuf, VP_DEPTH_CLAMP_RANGE)) {
      float z_min, z_max;
      panvk_depth_range(&cmdbuf->state.gfx,
                        &cmdbuf->vk.dynamic_graphics_state.vp,
                        &z_min, &z_max);
      cmdbuf->state.gfx.z_min = z_min;
      cmdbuf->state.gfx.z_max = z_max;
   }

   return VK_SUCCESS;
}
#endif

static VkResult
panvk_draw_prepare_fs_rsd(struct panvk_cmd_buffer *cmdbuf,
                          struct panvk_draw_data *draw)
{
   bool dirty = dyn_gfx_state_dirty(cmdbuf, RS_RASTERIZER_DISCARD_ENABLE) ||
                dyn_gfx_state_dirty(cmdbuf, RS_DEPTH_CLAMP_ENABLE) ||
                dyn_gfx_state_dirty(cmdbuf, RS_DEPTH_CLIP_ENABLE) ||
                dyn_gfx_state_dirty(cmdbuf, RS_DEPTH_BIAS_ENABLE) ||
                dyn_gfx_state_dirty(cmdbuf, RS_DEPTH_BIAS_FACTORS) ||
                dyn_gfx_state_dirty(cmdbuf, RS_LINE_MODE) ||
                /* line mode needs primitive topology */
                dyn_gfx_state_dirty(cmdbuf, IA_PRIMITIVE_TOPOLOGY) ||
                dyn_gfx_state_dirty(cmdbuf, CB_LOGIC_OP_ENABLE) ||
                dyn_gfx_state_dirty(cmdbuf, CB_LOGIC_OP) ||
                dyn_gfx_state_dirty(cmdbuf, CB_ATTACHMENT_COUNT) ||
                dyn_gfx_state_dirty(cmdbuf, CB_COLOR_WRITE_ENABLES) ||
                dyn_gfx_state_dirty(cmdbuf, CB_BLEND_ENABLES) ||
                dyn_gfx_state_dirty(cmdbuf, CB_BLEND_EQUATIONS) ||
                dyn_gfx_state_dirty(cmdbuf, CB_WRITE_MASKS) ||
                dyn_gfx_state_dirty(cmdbuf, CB_BLEND_CONSTANTS) ||
                dyn_gfx_state_dirty(cmdbuf, COLOR_ATTACHMENT_MAP) ||
                dyn_gfx_state_dirty(cmdbuf, DS_DEPTH_TEST_ENABLE) ||
                dyn_gfx_state_dirty(cmdbuf, DS_DEPTH_WRITE_ENABLE) ||
                dyn_gfx_state_dirty(cmdbuf, DS_DEPTH_COMPARE_OP) ||
                dyn_gfx_state_dirty(cmdbuf, DS_DEPTH_COMPARE_OP) ||
                dyn_gfx_state_dirty(cmdbuf, DS_STENCIL_TEST_ENABLE) ||
                dyn_gfx_state_dirty(cmdbuf, DS_STENCIL_OP) ||
                dyn_gfx_state_dirty(cmdbuf, DS_STENCIL_COMPARE_MASK) ||
                dyn_gfx_state_dirty(cmdbuf, DS_STENCIL_WRITE_MASK) ||
                dyn_gfx_state_dirty(cmdbuf, DS_STENCIL_REFERENCE) ||
                dyn_gfx_state_dirty(cmdbuf, MS_RASTERIZATION_SAMPLES) ||
                dyn_gfx_state_dirty(cmdbuf, MS_SAMPLE_MASK) ||
                dyn_gfx_state_dirty(cmdbuf, MS_ALPHA_TO_COVERAGE_ENABLE) ||
                dyn_gfx_state_dirty(cmdbuf, MS_ALPHA_TO_ONE_ENABLE) ||
                gfx_state_dirty(cmdbuf, FS) || gfx_state_dirty(cmdbuf, OQ) ||
                gfx_state_dirty(cmdbuf, RENDER_STATE);

   if (!dirty) {
#if PAN_ARCH != 9
      draw->fs.rsd = cmdbuf->state.gfx.fs.rsd;
#endif
      return VK_SUCCESS;
   }

#if PAN_ARCH == 9
   const struct vk_dynamic_graphics_state *dyns =
      &cmdbuf->vk.dynamic_graphics_state;
   const struct vk_rasterization_state *rs = &dyns->rs;
   const struct vk_depth_stencil_state *ds = &dyns->ds;
   const struct panvk_shader_variant *fs =
      panvk_shader_only_variant(get_fs(cmdbuf));

   bool test_z = has_depth_att(cmdbuf) && ds->depth.test_enable;
   bool test_s = has_stencil_att(cmdbuf) && ds->stencil.test_enable;
   bool writes_z = writes_depth(cmdbuf);

   struct pan_ptr zs_ptr = panvk_cmd_alloc_desc(cmdbuf, DEPTH_STENCIL);
   if (!zs_ptr.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   pan_cast_and_pack(zs_ptr.cpu, DEPTH_STENCIL, cfg) {
      cfg.depth_function =
         test_z ? translate_compare_func(ds->depth.compare_op)
                : MALI_FUNC_ALWAYS;
      cfg.depth_write_enable = writes_z;

      cfg.depth_cull_enable = vk_rasterization_state_depth_clip_enable(rs);
      if (rs->depth_clamp_enable)
         cfg.depth_clamp_mode = MALI_DEPTH_CLAMP_MODE_BOUNDS;

      if (fs) {
         cfg.depth_source = pan_depth_source(&fs->info);
         cfg.stencil_from_shader = fs->info.fs.writes_stencil;
      }

      cfg.depth_bias_enable = rs->depth_bias.enable;
      cfg.depth_units = rs->depth_bias.constant_factor;
      cfg.depth_factor = rs->depth_bias.slope_factor;
      cfg.depth_bias_clamp = rs->depth_bias.clamp != 0.0f
                                ? rs->depth_bias.clamp
                                : -FLT_MAX;

      cfg.stencil_test_enable = test_s;

      if (test_s) {
         cfg.front_compare_function =
            translate_compare_func(ds->stencil.front.op.compare);
         cfg.front_stencil_fail =
            translate_stencil_op(ds->stencil.front.op.fail);
         cfg.front_depth_fail =
            translate_stencil_op(ds->stencil.front.op.depth_fail);
         cfg.front_depth_pass =
            translate_stencil_op(ds->stencil.front.op.pass);
         cfg.front_value_mask = ds->stencil.front.compare_mask;
         cfg.front_write_mask = ds->stencil.front.write_mask;
         cfg.front_reference_value = ds->stencil.front.reference;

         cfg.back_compare_function =
            translate_compare_func(ds->stencil.back.op.compare);
         cfg.back_stencil_fail =
            translate_stencil_op(ds->stencil.back.op.fail);
         cfg.back_depth_fail =
            translate_stencil_op(ds->stencil.back.op.depth_fail);
         cfg.back_depth_pass =
            translate_stencil_op(ds->stencil.back.op.pass);
         cfg.back_value_mask = ds->stencil.back.compare_mask;
         cfg.back_write_mask = ds->stencil.back.write_mask;
         cfg.back_reference_value = ds->stencil.back.reference;
      }
   }

   cmdbuf->state.gfx.fs.depth_stencil = zs_ptr.gpu;

   uint32_t bd_count = cmdbuf->state.gfx.render.fb.layout.rt_count;
   struct pan_ptr blend_ptr = {0};
   if (bd_count) {
      blend_ptr = panvk_cmd_alloc_desc_array(cmdbuf, bd_count, BLEND);
      if (!blend_ptr.gpu)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;

      if (fs) {
         panvk_per_arch(blend_emit_descs)(cmdbuf, blend_ptr.cpu);
      } else {
         struct mali_blend_packed *bds = blend_ptr.cpu;
         for (unsigned i = 0; i < bd_count; i++) {
            pan_pack(&bds[i], BLEND, cfg) {
               cfg.enable = false;
               cfg.internal.mode = MALI_BLEND_MODE_OFF;
            }
         }
      }
   }

   cmdbuf->state.gfx.fs.blend = blend_ptr.gpu;
   cmdbuf->state.gfx.fs.bd_count = bd_count;
#else
   const struct vk_dynamic_graphics_state *dyns =
      &cmdbuf->vk.dynamic_graphics_state;
   const struct vk_rasterization_state *rs = &dyns->rs;
   const struct vk_depth_stencil_state *ds = &dyns->ds;
   const struct vk_input_assembly_state *ia = &dyns->ia;
   const struct panvk_shader_variant *fs =
      panvk_shader_only_variant(get_fs(cmdbuf));
   const struct pan_shader_info *fs_info = fs ? &fs->info : NULL;
   uint32_t bd_count = cmdbuf->state.gfx.render.fb.layout.rt_count;
   bool test_s = has_stencil_att(cmdbuf) && ds->stencil.test_enable;
   bool test_z = has_depth_att(cmdbuf) && ds->depth.test_enable;
   bool writes_z = writes_depth(cmdbuf);
   bool writes_s = writes_stencil(cmdbuf);

   bool msaa = dyns->ms.rasterization_samples > 1;
   if ((ia->primitive_topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST ||
        ia->primitive_topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP) &&
       rs->line.mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM) {
      /* we need to disable MSAA when rendering bresenham lines.
       *
       * From the Vulkan spec:
       *   "When Bresenham lines are being rasterized, sample locations may
       *    all be treated as being at the pixel center (this may affect
       *    attribute and depth interpolation).""
       */
      msaa = false;
   }

   struct pan_ptr ptr = panvk_cmd_alloc_desc_aggregate(
      cmdbuf, PAN_DESC(RENDERER_STATE), PAN_DESC_ARRAY(bd_count, BLEND));
   if (!ptr.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   struct mali_renderer_state_packed *rsd = ptr.cpu;
   struct mali_blend_packed *bds = ptr.cpu + pan_size(RENDERER_STATE);
   struct panvk_blend_info *binfo = &cmdbuf->state.gfx.cb.info;

   uint64_t fs_code = panvk_shader_variant_get_dev_addr(fs);

   if (fs_info != NULL) {
      panvk_per_arch(blend_emit_descs)(cmdbuf, bds);
   } else {
      for (unsigned i = 0; i < bd_count; i++) {
         pan_pack(&bds[i], BLEND, cfg) {
            cfg.enable = false;
            cfg.internal.mode = MALI_BLEND_MODE_OFF;
         }
      }
   }

   pan_pack(rsd, RENDERER_STATE, cfg) {
      bool alpha_to_coverage = dyns->ms.alpha_to_coverage_enable;

      if (fs) {
         pan_shader_prepare_rsd(fs_info, fs_code, &cfg);

         uint8_t rt_mask = cmdbuf->state.gfx.render.bound_attachments &
                           MESA_VK_RP_ATTACHMENT_ANY_COLOR_BITS;
         uint8_t rt_written = color_attachment_written_mask(
            fs, &cmdbuf->vk.dynamic_graphics_state.cal);
         uint8_t rt_read = color_attachment_read_mask(fs, &dyns->ial, rt_mask);
         enum pan_earlyzs_zs_tilebuf_read zs_read =
            (z_attachment_read(fs, &dyns->ial) ||
             s_attachment_read(fs, &dyns->ial))
               ? PAN_EARLYZS_ZS_TILEBUF_READ_NO_OPT
               : PAN_EARLYZS_ZS_TILEBUF_NOT_READ;

         cfg.properties.allow_forward_pixel_to_kill =
            fs_info->fs.can_fpk && !(rt_mask & ~rt_written) &&
            !(rt_read & rt_written) && !alpha_to_coverage &&
            !binfo->any_dest_read;

         bool writes_zs = writes_z || writes_s;
         bool zs_always_passes = ds_test_always_passes(cmdbuf);
         bool oq = cmdbuf->state.gfx.occlusion_query.mode !=
                   MALI_OCCLUSION_MODE_DISABLED;

         struct pan_earlyzs_state earlyzs =
            pan_earlyzs_get(fs->fs.earlyzs_lut, writes_zs || oq,
                            alpha_to_coverage, zs_always_passes, zs_read);

         /* early ZS check for FPK is performed by HW on v7+ */
         cfg.properties.allow_forward_pixel_to_be_killed =
            !fs->info.writes_global &&
            ((PAN_ARCH > 6) || earlyzs.kill != MALI_PIXEL_KILL_FORCE_LATE);

         cfg.properties.pixel_kill_operation = earlyzs.kill;
         cfg.properties.zs_update_operation = earlyzs.update;
         cfg.multisample_misc.evaluate_per_sample =
            (fs->info.fs.sample_shading && dyns->ms.rasterization_samples > 1);
      } else {
         cfg.properties.depth_source = MALI_DEPTH_SOURCE_FIXED_FUNCTION;
         cfg.properties.allow_forward_pixel_to_kill = true;
         cfg.properties.allow_forward_pixel_to_be_killed = true;
         cfg.properties.zs_update_operation = MALI_PIXEL_KILL_FORCE_EARLY;
      }

      cfg.multisample_misc.multisample_enable = msaa;
      cfg.multisample_misc.sample_mask = dyns->ms.sample_mask;

      cfg.multisample_misc.depth_function =
         test_z ? translate_compare_func(ds->depth.compare_op)
                : MALI_FUNC_ALWAYS;

      cfg.multisample_misc.depth_write_mask = writes_z;
      cfg.multisample_misc.fixed_function_near_discard =
      cfg.multisample_misc.fixed_function_far_discard =
         vk_rasterization_state_depth_clip_enable(rs);
      cfg.multisample_misc.fixed_function_depth_range_fixed =
         !rs->depth_clamp_enable;
      cfg.multisample_misc.shader_depth_range_fixed = true;

      cfg.stencil_mask_misc.stencil_enable = test_s;
      cfg.stencil_mask_misc.alpha_to_coverage = alpha_to_coverage;
      cfg.stencil_mask_misc.alpha_test_compare_function = MALI_FUNC_ALWAYS;
      cfg.stencil_mask_misc.front_facing_depth_bias = rs->depth_bias.enable;
      cfg.stencil_mask_misc.back_facing_depth_bias = rs->depth_bias.enable;

      if (rs->line.mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM)
         cfg.stencil_mask_misc.aligned_line_ends = true;

      cfg.depth_units = rs->depth_bias.constant_factor;
      cfg.depth_factor = rs->depth_bias.slope_factor;
      cfg.depth_bias_clamp = rs->depth_bias.clamp;

      cfg.stencil_front.mask = ds->stencil.front.compare_mask;
      cfg.stencil_back.mask = ds->stencil.back.compare_mask;

      cfg.stencil_mask_misc.stencil_mask_front = ds->stencil.front.write_mask;
      cfg.stencil_mask_misc.stencil_mask_back = ds->stencil.back.write_mask;

      cfg.stencil_front.reference_value = ds->stencil.front.reference;
      cfg.stencil_back.reference_value = ds->stencil.back.reference;

      if (test_s) {
         cfg.stencil_front.compare_function =
            translate_compare_func(ds->stencil.front.op.compare);
         cfg.stencil_front.stencil_fail =
            translate_stencil_op(ds->stencil.front.op.fail);
         cfg.stencil_front.depth_fail =
            translate_stencil_op(ds->stencil.front.op.depth_fail);
         cfg.stencil_front.depth_pass =
            translate_stencil_op(ds->stencil.front.op.pass);
         cfg.stencil_back.compare_function =
            translate_compare_func(ds->stencil.back.op.compare);
         cfg.stencil_back.stencil_fail =
            translate_stencil_op(ds->stencil.back.op.fail);
         cfg.stencil_back.depth_fail =
            translate_stencil_op(ds->stencil.back.op.depth_fail);
         cfg.stencil_back.depth_pass =
            translate_stencil_op(ds->stencil.back.op.pass);
      }
   }

   cmdbuf->state.gfx.fs.rsd = ptr.gpu;
   draw->fs.rsd = cmdbuf->state.gfx.fs.rsd;
#endif
   return VK_SUCCESS;
}

static VkResult
panvk_draw_prepare_tiler_context(struct panvk_cmd_buffer *cmdbuf,
                                 struct panvk_draw_data *draw)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   VkResult result =
      panvk_per_arch(cmd_prepare_tiler_context)(cmdbuf, draw->info.layer_id);
   if (result != VK_SUCCESS)
      return result;

   draw->tiler_ctx = &batch->tiler.ctx;
   return VK_SUCCESS;
}

static VkResult
panvk_draw_prepare_varyings(struct panvk_cmd_buffer *cmdbuf,
                            struct panvk_draw_data *draw)
{
#if PAN_ARCH == 9
   const struct panvk_shader_variant *vs =
      get_hw_vs(cmdbuf);
   /* draw->info.prim is the GS output primitive with a GS. */
   bool writes_point_size =
      vs->info.vs.writes_point_size && draw->info.prim == MESA_PRIM_POINTS;

   if (writes_point_size) {
      draw->psiz = 0;
   } else if (u_reduced_prim(draw->info.prim) == MESA_PRIM_LINES) {
      draw->line_width = cmdbuf->vk.dynamic_graphics_state.rs.line.width;
   } else {
      draw->line_width = 1.0f;
   }

   return VK_SUCCESS;
#else
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   const struct panvk_shader_variant *vs =
      get_hw_vs(cmdbuf);
   const struct panvk_shader_link *link = &cmdbuf->state.gfx.link;
   struct pan_ptr bufs = panvk_cmd_alloc_desc_array(
      cmdbuf, PANVK_VARY_BUF_MAX + 1, ATTRIBUTE_BUFFER);
   if (!bufs.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   struct mali_attribute_buffer_packed *buf_descs = bufs.cpu;
   const struct vk_input_assembly_state *ia =
      &cmdbuf->vk.dynamic_graphics_state.ia;
   bool writes_point_size =
      vs->info.vs.writes_point_size &&
      ia->primitive_topology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
   uint64_t psiz_buf = 0;

   for (unsigned i = 0; i < PANVK_VARY_BUF_MAX; i++) {
      uint32_t buf_size;
      uint64_t buf_addr;
      if (is_indirect_draw(draw)) {
         buf_addr = dev->poly_heap.buffer->addr.dev;
         buf_size = 0;
      } else {
         buf_size = draw->padded_vertex_count * draw->info.instance.count *
                    link->buf_strides[i];
         buf_addr =
            buf_size
               ? panvk_cmd_alloc_dev_mem(cmdbuf, varying, buf_size, 64).gpu
               : 0;

         if (buf_size && !buf_addr)
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      }

      pan_pack(&buf_descs[i], ATTRIBUTE_BUFFER, cfg) {
         cfg.stride = link->buf_strides[i];
         cfg.size = buf_size;
         cfg.pointer = buf_addr;
      }

      if (i == PANVK_VARY_BUF_POSITION)
         draw->position = buf_addr;

      if (i == PANVK_VARY_BUF_PSIZ)
         psiz_buf = buf_addr;
   }

   /* We need an empty entry to stop prefetching on Bifrost */
   memset(bufs.cpu + (pan_size(ATTRIBUTE_BUFFER) * PANVK_VARY_BUF_MAX), 0,
          pan_size(ATTRIBUTE_BUFFER));

   if (writes_point_size)
      draw->psiz = psiz_buf;
   else if (ia->primitive_topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST ||
            ia->primitive_topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP)
      draw->line_width = cmdbuf->vk.dynamic_graphics_state.rs.line.width;
   else
      draw->line_width = 1.0f;

   draw->varying_bufs = bufs.gpu;
   draw->vs.varyings = panvk_priv_mem_dev_addr(link->vs.attribs);
   draw->fs.varyings = panvk_priv_mem_dev_addr(link->fs.attribs);
#endif
   return VK_SUCCESS;
}

#if PAN_ARCH != 9
static void
panvk_draw_emit_attrib_buf(
   const struct panvk_draw_data *draw,
   const struct vk_vertex_binding_state *buf_info, uint32_t stride,
   const struct panvk_attrib_buf *buf,
   struct mali_attribute_buffer_packed *desc,
   struct libpan_draw_helper_attrib_buf_info *helper_buf_info)
{
   uint64_t addr = buf->address & ~63ULL;
   unsigned size = buf->size + (buf->address & 63);
   unsigned divisor = draw->padded_vertex_count * buf_info->divisor;
   bool per_instance = buf_info->input_rate == VK_VERTEX_INPUT_RATE_INSTANCE;
   struct mali_attribute_buffer_packed *buf_ext = &desc[1];

   /* In case of indirect draw, the descriptor will be patched at runtime */
   if (helper_buf_info != NULL) {
      pan_pack(desc, ATTRIBUTE_BUFFER, cfg) {
         cfg.type = MALI_ATTRIBUTE_TYPE_1D;
         cfg.pointer = addr;
         cfg.size = size;
      }

      helper_buf_info->divisor = buf_info->divisor;
      helper_buf_info->stride = stride;
      helper_buf_info->per_instance = per_instance;
   } else if (draw->info.instance.count <= 1) {
      pan_pack(desc, ATTRIBUTE_BUFFER, cfg) {
         cfg.type = MALI_ATTRIBUTE_TYPE_1D;
         cfg.stride = per_instance ? 0 : stride;
         cfg.pointer = addr;
         cfg.size = size;
      }
   } else if (!per_instance) {
      pan_pack(desc, ATTRIBUTE_BUFFER, cfg) {
         cfg.type = MALI_ATTRIBUTE_TYPE_1D_MODULUS;
         cfg.divisor = draw->padded_vertex_count;
         cfg.stride = stride;
         cfg.pointer = addr;
         cfg.size = size;
      }
   } else if (!divisor) {
      /* instance_divisor == 0 means all instances share the same value.
       * Make it a 1D array with a zero stride.
       */
      pan_pack(desc, ATTRIBUTE_BUFFER, cfg) {
         cfg.type = MALI_ATTRIBUTE_TYPE_1D;
         cfg.stride = 0;
         cfg.pointer = addr;
         cfg.size = size;
      }
   } else if (util_is_power_of_two_or_zero(divisor)) {
      pan_pack(desc, ATTRIBUTE_BUFFER, cfg) {
         cfg.type = MALI_ATTRIBUTE_TYPE_1D_POT_DIVISOR;
         cfg.stride = stride;
         cfg.pointer = addr;
         cfg.size = size;
         cfg.divisor_r = __builtin_ctz(divisor);
      }
   } else {
      unsigned divisor_r = 0, divisor_e = 0;
      unsigned divisor_d =
         pan_compute_npot_divisor(divisor, &divisor_r, &divisor_e);
      pan_pack(desc, ATTRIBUTE_BUFFER, cfg) {
         cfg.type = MALI_ATTRIBUTE_TYPE_1D_NPOT_DIVISOR;
         cfg.stride = stride;
         cfg.pointer = addr;
         cfg.size = size;
         cfg.divisor_r = divisor_r;
         cfg.divisor_e = divisor_e;
      }

      pan_cast_and_pack(buf_ext, ATTRIBUTE_BUFFER_CONTINUATION_NPOT, cfg) {
         cfg.divisor_numerator = divisor_d;
         cfg.divisor = buf_info->divisor;
      }

      buf_ext = NULL;
   }

   /* If the buffer extension wasn't used, memset(0) */
   if (buf_ext)
      memset(buf_ext, 0, pan_size(ATTRIBUTE_BUFFER));
}

static void
panvk_draw_emit_attrib(const struct panvk_draw_data *draw,
                       const struct vk_vertex_attribute_state *attrib_info,
                       const struct vk_vertex_binding_state *buf_info,
                       const struct panvk_attrib_buf *buf,
                       struct mali_attribute_packed *desc,
                       struct libpan_draw_helper_attrib_info *helper_attrib_info)
{
   bool per_instance = buf_info->input_rate == VK_VERTEX_INPUT_RATE_INSTANCE;
   enum pipe_format f = vk_format_to_pipe_format(attrib_info->format);
   unsigned buf_idx = attrib_info->binding;

   pan_pack(desc, ATTRIBUTE, cfg) {
      cfg.buffer_index = buf_idx * 2;
      cfg.offset_enable = true;
      cfg.format = GENX(pan_format_from_pipe_format)(f)->hw;

      uint32_t offset = attrib_info->offset + (buf->address & 63);

      /* In case of indirect draw, the descriptor will be patched at runtime */
      if (helper_attrib_info != NULL) {
         helper_attrib_info->base_offset = offset;
         helper_attrib_info->stride = per_instance ? buf_info->stride : 0;
      } else {
         cfg.offset = offset;
         if (per_instance)
            cfg.offset += draw->info.instance.base * buf_info->stride;
      }
   }
}

/* Don't re-use vertex attributes, always re-emit them.  Descriptors depend on
 * per-draw parameters (e.g. vertex_count, instancing), which are likely to
 * change every draw, so don't bother trying to save an attribute[_buffer]
 * re-emission.
 */
static VkResult
panvk_draw_prepare_vs_attribs(struct panvk_cmd_buffer *cmdbuf,
                              struct panvk_draw_data *draw)
{
   const struct panvk_shader *vs = cmdbuf->state.gfx.vs.shader;
   const struct panvk_shader_variant *vs_variant =
      get_hw_vs(cmdbuf);
   const struct vk_dynamic_graphics_state *dyns =
      &cmdbuf->vk.dynamic_graphics_state;
   const struct vk_vertex_input_state *vi = dyns->vi;
   unsigned num_imgs = vs->desc_info.others.count[PANVK_BIFROST_DESC_TABLE_IMG];
   unsigned num_vbs = util_last_bit(vi->bindings_valid);
   unsigned num_vs_attribs =
      num_imgs ? MAX_VS_ATTRIBS
               : MAX2(util_last_bit(vi->attributes_valid),
                      vs_variant->info.attribute_count);
   unsigned attrib_count = num_vs_attribs + num_imgs;

   unsigned attrib_buf_count = (num_vbs + num_imgs) * 2;
   struct pan_ptr bufs = panvk_cmd_alloc_desc_array(
      cmdbuf, attrib_buf_count + 1, ATTRIBUTE_BUFFER);
   struct mali_attribute_buffer_packed *attrib_buf_descs = bufs.cpu;
   struct pan_ptr attribs =
      panvk_cmd_alloc_desc_array(cmdbuf, attrib_count, ATTRIBUTE);
   struct mali_attribute_packed *attrib_descs = attribs.cpu;

   if (!bufs.gpu || (attrib_count && !attribs.gpu))
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   struct libpan_draw_helper_attrib_buf_info *bufs_infos = NULL;
   struct libpan_draw_helper_attrib_info *attribs_infos = NULL;

   if (is_indirect_draw(draw)) {
      struct pan_ptr bufs_infos_storage = panvk_cmd_alloc_dev_mem(
         cmdbuf, desc,
         num_vbs * sizeof(struct libpan_draw_helper_attrib_buf_info), 8);
      struct pan_ptr attribs_infos_storage = panvk_cmd_alloc_dev_mem(
         cmdbuf, desc,
         num_vs_attribs * sizeof(struct libpan_draw_helper_attrib_info), 8);

      if (!bufs_infos_storage.gpu ||
          (num_vs_attribs && !attribs_infos_storage.gpu))
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;

      cmdbuf->state.gfx.vs.indirect_attrib_bufs_infos = bufs_infos_storage.gpu;
      cmdbuf->state.gfx.vs.indirect_attribs_infos = attribs_infos_storage.gpu;
      bufs_infos = bufs_infos_storage.cpu;
      attribs_infos = attribs_infos_storage.cpu;
   }

   for (unsigned i = 0; i < num_vbs; i++) {
      if (vi->bindings_valid & BITFIELD_BIT(i)) {
         struct libpan_draw_helper_attrib_buf_info *helper_buf_info =
            bufs_infos ? &bufs_infos[i] : NULL;
         panvk_draw_emit_attrib_buf(draw, &vi->bindings[i],
                                    dyns->vi_binding_strides[i],
                                    &cmdbuf->state.gfx.vb.bufs[i],
                                    &attrib_buf_descs[i * 2], helper_buf_info);
      } else {
         memset(&attrib_buf_descs[i * 2], 0, sizeof(*attrib_buf_descs) * 2);
      }
   }

   for (unsigned i = 0; i < num_vs_attribs; i++) {
      if (vi->attributes_valid & BITFIELD_BIT(i)) {
         unsigned buf_idx = vi->attributes[i].binding;
         struct libpan_draw_helper_attrib_info *helper_attrib_info =
            attribs_infos ? &attribs_infos[i] : NULL;
         panvk_draw_emit_attrib(draw, &vi->attributes[i],
                                &vi->bindings[buf_idx],
                                &cmdbuf->state.gfx.vb.bufs[buf_idx],
                                &attrib_descs[i], helper_attrib_info);
      } else {
         /* Unbound attributes read the zero default */
         pan_pack(&attrib_descs[i], ATTRIBUTE, cfg)
            cfg.format = MALI_PACK_FMT(CONSTANT, 0000, L);
      }
   }

   /* A NULL entry is needed to stop prefecting on Bifrost */
   memset(bufs.cpu + (pan_size(ATTRIBUTE_BUFFER) * attrib_buf_count), 0,
          pan_size(ATTRIBUTE_BUFFER));

   cmdbuf->state.gfx.vs.attrib_bufs = bufs.gpu;
   cmdbuf->state.gfx.vs.attribs = attribs.gpu;

   if (num_imgs) {
      cmdbuf->state.gfx.vs.desc.img_attrib_table =
         attribs.gpu + (MAX_VS_ATTRIBS * pan_size(ATTRIBUTE));
      cmdbuf->state.gfx.vs.desc.tables[PANVK_BIFROST_DESC_TABLE_IMG] =
         bufs.gpu + (num_vbs * pan_size(ATTRIBUTE_BUFFER) * 2);
   }

   return VK_SUCCESS;
}
#endif

static void
panvk_draw_prepare_attributes(struct panvk_cmd_buffer *cmdbuf,
                              struct panvk_draw_data *draw)
{
#if PAN_ARCH != 9
   panvk_draw_prepare_vs_attribs(cmdbuf, draw);
   draw->vs.attributes = cmdbuf->state.gfx.vs.attribs;
   draw->vs.attribute_bufs = cmdbuf->state.gfx.vs.attrib_bufs;
   draw->indirect_info.attribs = cmdbuf->state.gfx.vs.indirect_attribs_infos;
   draw->indirect_info.attrib_bufs =
      cmdbuf->state.gfx.vs.indirect_attrib_bufs_infos;
#endif
}

#if PAN_ARCH != 9
static void
panvk_emit_viewport(struct panvk_cmd_buffer *cmdbuf,
                    struct mali_viewport_packed *vpd)
{
   const struct vk_viewport_state *vp = &cmdbuf->vk.dynamic_graphics_state.vp;

   if (vp->viewport_count < 1)
      return;

   const VkViewport *viewport = &vp->viewports[0];
   const VkRect2D *scissor = &vp->scissors[0];
   float minz, maxz;
   panvk_depth_range(&cmdbuf->state.gfx, &cmdbuf->vk.dynamic_graphics_state.vp,
                     &minz, &maxz);

   /* The spec says "width must be greater than 0.0" */
   assert(viewport->width >= 0);
   int minx = (int)viewport->x;
   int maxx = (int)(viewport->x + viewport->width);

   /* Viewport height can be negative */
   int miny = MIN2((int)viewport->y, (int)(viewport->y + viewport->height));
   int maxy = MAX2((int)viewport->y, (int)(viewport->y + viewport->height));

   assert(scissor->offset.x >= 0 && scissor->offset.y >= 0);
   minx = MAX2(scissor->offset.x, minx);
   miny = MAX2(scissor->offset.y, miny);
   maxx = MIN2(scissor->offset.x + scissor->extent.width, maxx);
   maxy = MIN2(scissor->offset.y + scissor->extent.height, maxy);

   /* Make sure we don't end up with a max < min when width/height is 0 */
   maxx = maxx > minx ? maxx - 1 : maxx;
   maxy = maxy > miny ? maxy - 1 : maxy;

   /* Clamp viewport scissor to valid range */
   minx = CLAMP(minx, 0, UINT16_MAX);
   maxx = CLAMP(maxx, 0, UINT16_MAX);
   miny = CLAMP(miny, 0, UINT16_MAX);
   maxy = CLAMP(maxy, 0, UINT16_MAX);

   pan_pack(vpd, VIEWPORT, cfg) {
      cfg.scissor_minimum_x = minx;
      cfg.scissor_minimum_y = miny;
      cfg.scissor_maximum_x = maxx;
      cfg.scissor_maximum_y = maxy;
      cfg.minimum_z = minz;
      cfg.maximum_z = maxz;
   }
}

static VkResult
panvk_draw_prepare_viewport(struct panvk_cmd_buffer *cmdbuf,
                            struct panvk_draw_data *draw)
{
   /* When rasterizerDiscardEnable is active, it is allowed to have viewport and
    * scissor disabled.
    * As a result, we define an empty one.
    */
   if (!cmdbuf->state.gfx.vpd || dyn_gfx_state_dirty(cmdbuf, VP_VIEWPORTS) ||
       dyn_gfx_state_dirty(cmdbuf, VP_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE) ||
       dyn_gfx_state_dirty(cmdbuf, VP_SCISSORS) ||
       dyn_gfx_state_dirty(cmdbuf, RS_DEPTH_CLIP_ENABLE) ||
       dyn_gfx_state_dirty(cmdbuf, RS_DEPTH_CLAMP_ENABLE) ||
       dyn_gfx_state_dirty(cmdbuf, VP_DEPTH_CLAMP_RANGE)) {
      struct pan_ptr vp = panvk_cmd_alloc_desc(cmdbuf, VIEWPORT);
      if (!vp.gpu)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;

      panvk_emit_viewport(cmdbuf, vp.cpu);
      cmdbuf->state.gfx.vpd = vp.gpu;
   }

   draw->viewport = cmdbuf->state.gfx.vpd;
   return VK_SUCCESS;
}
#endif

#if PAN_ARCH != 9
static void
panvk_emit_vertex_dcd(struct panvk_cmd_buffer *cmdbuf,
                      const struct panvk_draw_data *draw,
                      struct mali_draw_packed *dcd)
{
   const struct panvk_shader_variant *vs =
      get_hw_vs(cmdbuf);
   const struct panvk_shader_desc_state *vs_desc_state =
      &cmdbuf->state.gfx.vs.desc;

   pan_pack(dcd, DRAW, cfg) {
      cfg.state = panvk_priv_mem_dev_addr(vs->rsd);
      cfg.attributes = draw->vs.attributes;
      cfg.attribute_buffers = draw->vs.attribute_bufs;
      cfg.varyings = draw->vs.varyings;
      cfg.varying_buffers = draw->varying_bufs;
      cfg.thread_storage = draw->tls;

      /* In case of indirect draw, the descriptor will be patched at runtime */
      if (!is_indirect_draw(draw)) {
         cfg.offset_start = draw->info.vertex.raw_offset;
         cfg.instance_size =
            draw->info.instance.count > 1 ? draw->padded_vertex_count : 1;
      }

      cfg.uniform_buffers = vs_desc_state->tables[PANVK_BIFROST_DESC_TABLE_UBO];
      cfg.push_uniforms = cmdbuf->state.gfx.hw_vs.push_uniforms;
      cfg.textures = vs_desc_state->tables[PANVK_BIFROST_DESC_TABLE_TEXTURE];
      cfg.samplers = vs_desc_state->tables[PANVK_BIFROST_DESC_TABLE_SAMPLER];
   }
}

static VkResult
panvk_draw_prepare_vertex_job(struct panvk_cmd_buffer *cmdbuf,
                              struct panvk_draw_data *draw)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   struct pan_ptr ptr = panvk_cmd_alloc_desc(cmdbuf, COMPUTE_JOB);
   if (!ptr.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   util_dynarray_append(&batch->jobs, ptr.cpu);
   draw->jobs.vertex = ptr;

   memcpy(pan_section_ptr(ptr.cpu, COMPUTE_JOB, INVOCATION), &draw->invocation,
          pan_size(INVOCATION));

   pan_section_pack(ptr.cpu, COMPUTE_JOB, PARAMETERS, cfg) {
      cfg.job_task_split = 5;
   }

   panvk_emit_vertex_dcd(cmdbuf, draw,
                         pan_section_ptr(ptr.cpu, COMPUTE_JOB, DRAW));
   return VK_SUCCESS;
}
#endif

static enum mali_draw_mode
translate_prim(enum mesa_prim prim)
{
   switch (prim) {
   case MESA_PRIM_POINTS:
      return MALI_DRAW_MODE_POINTS;
   case MESA_PRIM_LINES:
      return MALI_DRAW_MODE_LINES;
   case MESA_PRIM_LINE_STRIP:
      return MALI_DRAW_MODE_LINE_STRIP;
   case MESA_PRIM_TRIANGLES:
      return MALI_DRAW_MODE_TRIANGLES;
   case MESA_PRIM_TRIANGLE_STRIP:
      return MALI_DRAW_MODE_TRIANGLE_STRIP;
   case MESA_PRIM_TRIANGLE_FAN:
      return MALI_DRAW_MODE_TRIANGLE_FAN;
#if PAN_ARCH >= 9
   case MESA_PRIM_LINES_ADJACENCY:
      return MALI_DRAW_MODE_LINES_ADJACENCY;
   case MESA_PRIM_LINE_STRIP_ADJACENCY:
      return MALI_DRAW_MODE_LINE_STRIP_ADJACENCY;
   case MESA_PRIM_TRIANGLES_ADJACENCY:
      return MALI_DRAW_MODE_TRIANGLES_ADJACENCY;
   case MESA_PRIM_TRIANGLE_STRIP_ADJACENCY:
      return MALI_DRAW_MODE_TRIANGLE_STRIP_ADJACENCY;
#endif
   default:
      UNREACHABLE("Invalid primitive type");
   }
}

static void
panvk_emit_tiler_primitive(struct panvk_cmd_buffer *cmdbuf,
                           const struct panvk_draw_data *draw,
                           struct mali_primitive_packed *prim)
{
   const struct panvk_shader_variant *vs =
      get_hw_vs(cmdbuf);
   const struct panvk_shader_variant *fs =
      panvk_shader_only_variant(get_fs(cmdbuf));
   const struct vk_dynamic_graphics_state *dyns =
      &cmdbuf->vk.dynamic_graphics_state;
   const struct vk_rasterization_state *rs = &dyns->rs;
   /* draw->info.prim is the GS output primitive with a GS. */
   bool writes_point_size =
      vs->info.vs.writes_point_size && draw->info.prim == MESA_PRIM_POINTS;
   bool secondary_shader = vs->info.vs.secondary_enable && fs != NULL;
   /* Only a GS rasterization shader writes gl_PrimitiveID. */
   assert(cmdbuf->state.gfx.gs.shader ||
          !(vs->info.outputs_written & VARYING_BIT_PRIMITIVE_ID));
   bool fs_reads_primitive_id = fs ? fs->info.fs.reads_primitive_id : false;

   pan_pack(prim, PRIMITIVE, cfg) {
      cfg.draw_mode = translate_prim(draw->info.prim);
      if (writes_point_size)
         cfg.point_size_array_format = MALI_POINT_SIZE_ARRAY_FORMAT_FP16;
      cfg.primitive_index_enable = fs_reads_primitive_id;
#if PAN_ARCH == 9
      cfg.primitive_index_override = fs_reads_primitive_id;

      cfg.layer_index_enable =
         (vs->info.outputs_written & VARYING_BIT_LAYER) ||
         (fs && (fs->info.outputs_written & VARYING_BIT_LAYER));

      cfg.allow_rotating_primitives = false;
      cfg.primitive_restart = draw->info.index.restart_enable;

      if (draw->info.index.index_size) {
         switch (draw->info.index.index_size) {
         case 4:
            cfg.index_type = MALI_INDEX_TYPE_UINT32;
            break;
         case 2:
            cfg.index_type = MALI_INDEX_TYPE_UINT16;
            break;
         case 1:
            cfg.index_type = MALI_INDEX_TYPE_UINT8;
            break;
         default:
            UNREACHABLE("Invalid index size");
         }
      }

      cfg.base_vertex_offset = draw->info.vertex.base;
      /* Zero-based instance ID: Mali adds the instance offset before the
       * instance divisor, which is wrong for divisors other than 1. The
       * per-instance attribute offsets and the base_instance sysval carry
       * firstInstance instead.
       */
      cfg.instance_offset = 0;
      cfg.index_count = draw->info.vertex.count;
#else
      cfg.primitive_index_writeback = fs_reads_primitive_id;

      cfg.first_provoking_vertex =
         cmdbuf->state.gfx.render.first_provoking_vertex != U_TRISTATE_NO;

      if (draw->info.index.restart_enable)
         cfg.primitive_restart = MALI_PRIMITIVE_RESTART_IMPLICIT;
      cfg.job_task_split = 6;

      if (draw->info.index.index_size) {
         switch (draw->info.index.index_size) {
         case 4:
            cfg.index_type = MALI_INDEX_TYPE_UINT32;
            break;
         case 2:
            cfg.index_type = MALI_INDEX_TYPE_UINT16;
            break;
         case 1:
            cfg.index_type = MALI_INDEX_TYPE_UINT8;
            break;
         default:
            UNREACHABLE("Invalid index size");
         }
      }

      /* In case of indirect draw, the descriptor will be patched at runtime */
      cfg.index_count = is_indirect_draw(draw) ? 1 : draw->info.vertex.count;

      if (draw->cpu_index_bounds) {
         cfg.indices = draw->info.index.buffer_dev_addr +
                       draw->info.index.offset * draw->info.index.index_size;
         cfg.base_vertex_offset =
            (int64_t)draw->info.vertex.base - draw->info.vertex.raw_offset;
      }
#endif

      cfg.low_depth_cull = cfg.high_depth_cull =
         vk_rasterization_state_depth_clip_enable(rs);

      cfg.secondary_shader = secondary_shader;
   }
}

static void
panvk_emit_tiler_primitive_size(struct panvk_cmd_buffer *cmdbuf,
                                const struct panvk_draw_data *draw,
                                struct mali_primitive_size_packed *primsz)
{
   const struct panvk_shader_variant *vs =
      get_hw_vs(cmdbuf);
   const bool writes_point_size =
      vs->info.vs.writes_point_size && draw->info.prim == MESA_PRIM_POINTS;

   pan_pack(primsz, PRIMITIVE_SIZE, cfg) {
      if (writes_point_size) {
         cfg.size_array = draw->psiz;
      } else {
         cfg.fixed_sized = draw->line_width;
      }
   }
}

#if PAN_ARCH == 9
/* LOCAL (Valkyrie, RP4-90 perf): no clip-distance slot and no cull
 * indicator in the pre-rasterization shader's outputs (an FS reads 0 for
 * them: no clip/cull discard). Slot locations as in panvk_vX_shader.c. */
static bool
panvk_hw_vs_writes_no_clip(const struct panvk_shader_variant *vs)
{
   const struct pan_varying_layout *l = &vs->info.varyings.formats;
   return !pan_varying_layout_find_slot(l, VARYING_SLOT_CLIP_DIST0) &&
          !pan_varying_layout_find_slot(l, VARYING_SLOT_CLIP_DIST1) &&
          !pan_varying_layout_find_slot(l, VARYING_SLOT_BOUNDING_BOX0) &&
          !pan_varying_layout_find_slot(l, VARYING_SLOT_BOUNDING_BOX1);
}
#endif

static void
panvk_emit_tiler_dcd(struct panvk_cmd_buffer *cmdbuf,
                     const struct panvk_draw_data *draw,
                     struct mali_draw_packed *dcd)
{
   struct panvk_shader_desc_state *fs_desc_state = &cmdbuf->state.gfx.fs.desc;
   const struct vk_rasterization_state *rs =
      &cmdbuf->vk.dynamic_graphics_state.rs;

   enum mesa_prim reduced_prim = u_reduced_prim(draw->info.prim);
   const bool non_polygon = reduced_prim != MESA_PRIM_TRIANGLES;

   pan_pack(dcd, DRAW, cfg) {
#if PAN_ARCH == 9
      const struct vk_dynamic_graphics_state *dyns =
         &cmdbuf->vk.dynamic_graphics_state;
      const struct panvk_shader_variant *fs =
         panvk_shader_only_variant(get_fs(cmdbuf));
      bool msaa = dyns->ms.rasterization_samples > 1;
      if (reduced_prim == MESA_PRIM_LINES &&
          rs->line.mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM) {
         msaa = false;
      }

      bool alpha_to_coverage = dyns->ms.alpha_to_coverage_enable;

      uint8_t rt_mask = cmdbuf->state.gfx.render.bound_attachments &
                        MESA_VK_RP_ATTACHMENT_ANY_COLOR_BITS;
      uint8_t rt_written = 0;
      uint8_t rt_read = 0;
      if (fs) {
         rt_written = color_attachment_written_mask(fs, &dyns->cal);
         rt_read = color_attachment_read_mask(fs, &dyns->ial, rt_mask);
      }

      /* LOCAL (RP4-3): tile-local in-pass barriers are implemented as
       * rasterization-order access for the rest of the pass. */
      const VkImageAspectFlags roa =
         cmdbuf->vk.dynamic_graphics_state.rasterization_order_access |
         cmdbuf->state.gfx.render.fb_barrier_roa;
      bool roa_color = roa & VK_IMAGE_ASPECT_COLOR_BIT;

      cfg.flags_0.front_face_ccw =
         rs->front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE;
      /* LOCAL (Valkyrie, RP4-93): the tessellator emits clockwise
       * triangles; the TES rasterized directly flips the facing instead of
       * the indices (as Honeykrisp). */
      if (cmdbuf->state.gfx.tes.shader && !cmdbuf->state.gfx.gs.shader) {
         cfg.flags_0.front_face_ccw ^= jm_tess_info(cmdbuf).ccw;
         cfg.flags_0.front_face_ccw ^=
            dyns->ts.domain_origin ==
            VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT;
      }
      cfg.flags_0.cull_front_face =
         !non_polygon && (rs->cull_mode & VK_CULL_MODE_FRONT_BIT) != 0;
      cfg.flags_0.cull_back_face =
         !non_polygon && (rs->cull_mode & VK_CULL_MODE_BACK_BIT) != 0;

      cfg.flags_0.multisample_enable = msaa;
      /* Single-sampled rendering still honours bit 0 of the sample mask
       * (a mask of 0 discards everything); keep all bits set otherwise. */
      cfg.flags_1.sample_mask =
         msaa ? dyns->ms.sample_mask
              : ((dyns->ms.sample_mask & 1) ? 0xFFFF : 0);

      cfg.flags_0.aligned_line_ends =
         rs->line.mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM;

      cfg.vertex_array.packet = true;

      cfg.minimum_z = cmdbuf->state.gfx.z_min;
      cfg.maximum_z = cmdbuf->state.gfx.z_max;

      cfg.depth_stencil = cmdbuf->state.gfx.fs.depth_stencil;
      cfg.blend = cmdbuf->state.gfx.fs.blend;
      cfg.blend_count = cmdbuf->state.gfx.fs.bd_count;

      cfg.flags_0.occlusion_query = cmdbuf->state.gfx.occlusion_query.mode;
      cfg.occlusion = cmdbuf->state.gfx.occlusion_query.ptr;

      if (fs) {
         bool has_oq = cmdbuf->state.gfx.occlusion_query.mode !=
                       MALI_OCCLUSION_MODE_DISABLED;
         bool writes_zs = writes_depth(cmdbuf) || writes_stencil(cmdbuf);

         enum pan_earlyzs_zs_tilebuf_read zs_read =
            PAN_EARLYZS_ZS_TILEBUF_NOT_READ;

         if (z_attachment_read(fs, &dyns->ial) ||
             s_attachment_read(fs, &dyns->ial))
            zs_read = PAN_EARLYZS_ZS_TILEBUF_READ_NO_OPT;

         if (roa & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT))
            zs_read = PAN_EARLYZS_ZS_TILEBUF_READ_NO_OPT;

         /* LOCAL (Valkyrie, RP4-90 perf): an FS whose only discard is the
          * driver's clip/cull test, behind a shader that writes no clip
          * distance or cull indicator, never discards. */
         const bool noclip = fs->fs.clip_only_discard &&
                             panvk_hw_vs_writes_no_clip(get_hw_vs(cmdbuf));

         struct pan_earlyzs_state earlyzs =
            pan_earlyzs_get(noclip ? fs->fs.earlyzs_lut_noclip
                                   : fs->fs.earlyzs_lut,
                            writes_zs || has_oq,
                            alpha_to_coverage, ds_test_always_passes(cmdbuf),
                            zs_read);

         cfg.flags_0.pixel_kill_operation = earlyzs.kill;
         cfg.flags_0.zs_update_operation = earlyzs.update;

         VALK_STAT_ADD(draws, 1);
         VALK_STAT_ADD(late_update,
                       earlyzs.update == MALI_PIXEL_KILL_FORCE_LATE);
         VALK_STAT_ADD(late_kill, earlyzs.kill == MALI_PIXEL_KILL_FORCE_LATE);
         VALK_STAT_ADD(roa_zs, (roa & (VK_IMAGE_ASPECT_DEPTH_BIT |
                                       VK_IMAGE_ASPECT_STENCIL_BIT)) != 0);
         VALK_STAT_ADD(roa_color, roa_color);
         VALK_STAT_ADD(fs_discard, fs->info.fs.can_discard && !noclip);
         VALK_STAT_ADD(noclip, noclip);

         cfg.flags_0.allow_forward_pixel_to_kill =
            (noclip ? fs->fs.can_fpk_noclip : fs->info.fs.can_fpk) &&
            !(rt_mask & ~rt_written) &&
            !(rt_read & rt_written) && !alpha_to_coverage &&
            !cmdbuf->state.gfx.cb.info.any_dest_read && !roa_color;
         cfg.flags_0.allow_forward_pixel_to_be_killed = !fs->info.writes_global;

         cfg.flags_0.evaluate_per_sample =
            (fs->info.fs.sample_shading ||
             cmdbuf->state.gfx.cb.info.needs_shader) &&
            dyns->ms.rasterization_samples > 1;

         cfg.flags_0.shader_modifies_coverage =
            fs->info.fs.writes_coverage ||
            (fs->info.fs.can_discard && !noclip) || alpha_to_coverage;

         cfg.flags_0.alpha_to_coverage = alpha_to_coverage;

         cfg.flags_1.render_target_mask = rt_written;

         cfg.shader.resources = fs_desc_state->res_table;
         cfg.shader.thread_storage = draw->tls;
         cfg.shader.shader = panvk_priv_mem_dev_addr(fs->spd);
         cfg.shader.fau = cmdbuf->state.gfx.fs.push_uniforms;
         cfg.shader.fau_count = fs->fau.total_count;
      } else {
         cfg.flags_0.pixel_kill_operation = MALI_PIXEL_KILL_FORCE_EARLY;
         cfg.flags_0.zs_update_operation = MALI_PIXEL_KILL_FORCE_EARLY;
         cfg.flags_0.allow_forward_pixel_to_kill = true;
         cfg.flags_0.allow_forward_pixel_to_be_killed = true;
         cfg.flags_0.overdraw_alpha0 = true;
         cfg.flags_0.overdraw_alpha1 = true;
      }

      cfg.flags_0.scissor_to_bounding_box = true;
#else
      cfg.front_face_ccw = rs->front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE;
      cfg.cull_front_face =
         !non_polygon && (rs->cull_mode & VK_CULL_MODE_FRONT_BIT) != 0;
      cfg.cull_back_face =
         !non_polygon && (rs->cull_mode & VK_CULL_MODE_BACK_BIT) != 0;

      cfg.position = draw->position;
      cfg.state = draw->fs.rsd;
      cfg.attributes = fs_desc_state->img_attrib_table;
      cfg.attribute_buffers =
         fs_desc_state->tables[PANVK_BIFROST_DESC_TABLE_IMG];
      cfg.viewport = draw->viewport;
      cfg.varyings = draw->fs.varyings;
      cfg.varying_buffers = cfg.varyings ? draw->varying_bufs : 0;
      cfg.thread_storage = draw->tls;

      /* For all primitives but lines DRAW.flat_shading_vertex must
       * be set to 0 and the provoking vertex is selected with the
       * PRIMITIVE.first_provoking_vertex field.
       */
      if (reduced_prim == MESA_PRIM_LINES)
         cfg.flat_shading_vertex = true;

      /* In case of indirect draw, the descriptor will be patched at runtime */
      if (!is_indirect_draw(draw)) {
         cfg.offset_start = draw->info.vertex.raw_offset;
         cfg.instance_size =
            draw->info.instance.count > 1 ? draw->padded_vertex_count : 1;
         uint32_t primitives_per_instance =
            DIV_ROUND_UP(draw->padded_vertex_count,
                         mesa_vertices_per_prim(draw->info.prim));
         /* instance_primitive_size has the same restrictions as
          * padded_vertex_count, so we can use pan_padded_vertex_count here. */
         cfg.instance_primitive_size =
            pan_padded_vertex_count(primitives_per_instance);
      }

      cfg.uniform_buffers = fs_desc_state->tables[PANVK_BIFROST_DESC_TABLE_UBO];
      cfg.push_uniforms = cmdbuf->state.gfx.fs.push_uniforms;
      cfg.textures = fs_desc_state->tables[PANVK_BIFROST_DESC_TABLE_TEXTURE];
      cfg.samplers = fs_desc_state->tables[PANVK_BIFROST_DESC_TABLE_SAMPLER];

      cfg.occlusion_query = cmdbuf->state.gfx.occlusion_query.mode;
      cfg.occlusion = cmdbuf->state.gfx.occlusion_query.ptr;
#endif
   }
}

static void
set_provoking_vertex_mode(struct panvk_cmd_buffer *cmdbuf,
                          enum u_tristate first_provoking_vertex)
{
   struct panvk_cmd_graphics_state *state = &cmdbuf->state.gfx;

   if (first_provoking_vertex != U_TRISTATE_UNSET) {
#if PAN_ARCH == 9
      /* LOCAL: only vk_meta draws so far (e.g. vkCmdClearAttachments right
       * after vkCmdBeginRenderPass, as ARMSX2 does), which committed to FIRST
       * provisionally. The mode of a meta draw does not matter, so take the
       * application's mode: re-emit the current batch's tiler context (CPU
       * memory, not submitted yet); FBDs are emitted at batch close. Batches
       * already closed in this pass hold only meta draws. */
      if (state->render.provoking_vertex_provisional) {
         state->render.provoking_vertex_provisional = false;
         if (state->render.first_provoking_vertex != first_provoking_vertex) {
            state->render.first_provoking_vertex = first_provoking_vertex;
            panvk_per_arch(cmd_update_tiler_provoking_vertex)(cmdbuf);
         }
      }
#endif
      /* If this is not the first draw, first_provoking_vertex should match
       * the one from the previous draws. Unfortunately, we can't check it
       * when the render pass is inherited. */
      assert(state->render.first_provoking_vertex == U_TRISTATE_UNSET ||
             state->render.first_provoking_vertex == first_provoking_vertex);
      state->render.first_provoking_vertex = first_provoking_vertex;
   }

   /* Once we emit the first FBDs/TDs, we need to commit to a state. If we
    * choose the wrong one, we will fail the assert when the next application
    * draw happens (with a different state). Use PROVOKING_VERTEX_MODE_FIRST
    * because it's the vulkan default, and so likely to be right more often.
    *
    * TODO: handle this case better */
   if (state->render.first_provoking_vertex == U_TRISTATE_UNSET) {
      state->render.first_provoking_vertex = U_TRISTATE_YES;
#if PAN_ARCH == 9
      state->render.provoking_vertex_provisional = true;
#endif
   }
}

#if PAN_ARCH != 9
static VkResult
panvk_draw_prepare_tiler_job(struct panvk_cmd_buffer *cmdbuf,
                             struct panvk_draw_data *draw)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   struct pan_ptr ptr = panvk_cmd_alloc_desc(cmdbuf, TILER_JOB);
   util_dynarray_append(&batch->jobs, ptr.cpu);
   draw->jobs.tiler = ptr;

   memcpy(pan_section_ptr(ptr.cpu, TILER_JOB, INVOCATION), &draw->invocation,
          pan_size(INVOCATION));

   panvk_emit_tiler_primitive(cmdbuf, draw,
                              pan_section_ptr(ptr.cpu, TILER_JOB, PRIMITIVE));

   panvk_emit_tiler_primitive_size(
      cmdbuf, draw, pan_section_ptr(ptr.cpu, TILER_JOB, PRIMITIVE_SIZE));

   panvk_emit_tiler_dcd(cmdbuf, draw,
                        pan_section_ptr(ptr.cpu, TILER_JOB, DRAW));

   pan_section_pack(ptr.cpu, TILER_JOB, TILER, cfg) {
      cfg.address = PAN_ARCH >= 9 ? draw->tiler_ctx->valhall.desc
                                  : draw->tiler_ctx->bifrost.desc;
   }

   pan_section_pack(ptr.cpu, TILER_JOB, PADDING, padding)
      ;

   return VK_SUCCESS;
}
#endif

static VkResult
panvk_draw_prepare_idvs_job(struct panvk_cmd_buffer *cmdbuf,
                            struct panvk_draw_data *draw)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
#if PAN_ARCH == 9
   /* With a geometry shader, the hardware VS is the GS rasterization
    * variant, which uses the GS descriptors. */
   struct panvk_shader_desc_state *vs_desc_state =
      cmdbuf->state.gfx.gs.shader    ? &cmdbuf->state.gfx.gs.desc
      : cmdbuf->state.gfx.tes.shader ? &cmdbuf->state.gfx.tes.desc /* RP4-93 */
                                     : &cmdbuf->state.gfx.vs.desc;
   const struct panvk_shader_variant *vs =
      get_hw_vs(cmdbuf);
   const struct panvk_shader_variant *fs =
      panvk_shader_only_variant(get_fs(cmdbuf));
   bool secondary_shader = vs->info.vs.secondary_enable && fs != NULL;

   struct pan_ptr ptr = panvk_cmd_alloc_desc(cmdbuf, MALLOC_VERTEX_JOB);
   if (!ptr.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   /* LOCAL: command-buffer descriptor memory is recycled from earlier
    * command buffers and is not zeroed. Not every byte of the job is packed
    * below (the VARYING shader environment when there is no secondary
    * shader, and the padding between TILER and SCISSOR), so without this the
    * job carries a stale shader/resource-table pointer from whatever was at
    * this address before. Clear it, as the GL driver's v9 path ends up doing
    * for the VARYING section. */
   memset(ptr.cpu, 0, pan_size(MALLOC_VERTEX_JOB));

   util_dynarray_append(&batch->jobs, ptr.cpu);
   draw->jobs.idvs = ptr;

   panvk_emit_tiler_primitive(
      cmdbuf, draw, pan_section_ptr(ptr.cpu, MALLOC_VERTEX_JOB, PRIMITIVE));

   pan_section_pack(ptr.cpu, MALLOC_VERTEX_JOB, INSTANCE_COUNT, cfg) {
      cfg.count = draw->info.instance.count;
   }

   pan_section_pack(ptr.cpu, MALLOC_VERTEX_JOB, ALLOCATION, cfg) {
      if (secondary_shader) {
         unsigned sz = vs->info.varyings.formats.generic_size_B;
         cfg.vertex_packet_stride = sz + 16;
         cfg.vertex_attribute_stride = sz;
      } else {
         cfg.vertex_packet_stride = 16;
         cfg.vertex_attribute_stride = 0;
      }
   }

   pan_section_pack(ptr.cpu, MALLOC_VERTEX_JOB, TILER, cfg) {
      cfg.address = draw->tiler_ctx->valhall.desc;
   }

   STATIC_ASSERT(sizeof(cmdbuf->state.gfx.scissor) == pan_size(SCISSOR));
   memcpy(pan_section_ptr(ptr.cpu, MALLOC_VERTEX_JOB, SCISSOR),
          &cmdbuf->state.gfx.scissor, pan_size(SCISSOR));

   panvk_emit_tiler_primitive_size(
      cmdbuf, draw,
      pan_section_ptr(ptr.cpu, MALLOC_VERTEX_JOB, PRIMITIVE_SIZE));

   pan_section_pack(ptr.cpu, MALLOC_VERTEX_JOB, INDICES, cfg) {
      cfg.address = draw->info.index.buffer_dev_addr + draw->info.index.offset;
   }

   panvk_emit_tiler_dcd(cmdbuf, draw,
                        pan_section_ptr(ptr.cpu, MALLOC_VERTEX_JOB, DRAW));

   pan_section_pack(ptr.cpu, MALLOC_VERTEX_JOB, POSITION, cfg) {
      cfg.resources = vs_desc_state->res_table;
      cfg.thread_storage = draw->tls;
      cfg.shader = panvk_priv_mem_dev_addr(
         draw->info.prim == MESA_PRIM_POINTS ? vs->spds.pos_points
                                             : vs->spds.pos_triangles);
      cfg.fau = cmdbuf->state.gfx.hw_vs.push_uniforms;
      cfg.fau_count = vs->fau.total_count;
   }

   if (secondary_shader) {
      pan_section_pack(ptr.cpu, MALLOC_VERTEX_JOB, VARYING, cfg) {
         cfg.resources = vs_desc_state->res_table;
         cfg.thread_storage = draw->tls;
         cfg.shader = panvk_priv_mem_dev_addr(vs->spds.var);
         cfg.fau = cmdbuf->state.gfx.hw_vs.push_uniforms;
         cfg.fau_count = vs->fau.total_count;
      }
   }
#else
   struct pan_ptr ptr = panvk_cmd_alloc_desc(cmdbuf, INDEXED_VERTEX_JOB);
   if (!ptr.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   util_dynarray_append(&batch->jobs, ptr.cpu);
   draw->jobs.idvs = ptr;

   memcpy(pan_section_ptr(ptr.cpu, INDEXED_VERTEX_JOB, INVOCATION),
          &draw->invocation, pan_size(INVOCATION));

   panvk_emit_tiler_primitive(
      cmdbuf, draw, pan_section_ptr(ptr.cpu, INDEXED_VERTEX_JOB, PRIMITIVE));

   panvk_emit_tiler_primitive_size(
      cmdbuf, draw,
      pan_section_ptr(ptr.cpu, INDEXED_VERTEX_JOB, PRIMITIVE_SIZE));

   pan_section_pack(ptr.cpu, INDEXED_VERTEX_JOB, TILER, cfg) {
      cfg.address = PAN_ARCH >= 9 ? draw->tiler_ctx->valhall.desc
                                  : draw->tiler_ctx->bifrost.desc;
   }

   pan_section_pack(ptr.cpu, INDEXED_VERTEX_JOB, PADDING, _) {
   }

   panvk_emit_tiler_dcd(
      cmdbuf, draw,
      pan_section_ptr(ptr.cpu, INDEXED_VERTEX_JOB, FRAGMENT_DRAW));

   panvk_emit_vertex_dcd(
      cmdbuf, draw, pan_section_ptr(ptr.cpu, INDEXED_VERTEX_JOB, VERTEX_DRAW));
#endif
   return VK_SUCCESS;
}

#if PAN_ARCH != 9
static VkResult
panvk_draw_prepare_vs_copy_desc_job(struct panvk_cmd_buffer *cmdbuf,
                                    struct panvk_draw_data *draw)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   const struct panvk_shader_desc_info *vs_desc_info =
      &cmdbuf->state.gfx.vs.shader->desc_info;
   const struct panvk_shader_desc_state *vs_desc_state =
      &cmdbuf->state.gfx.vs.desc;
   const struct vk_vertex_input_state *vi =
      cmdbuf->vk.dynamic_graphics_state.vi;
   unsigned num_vbs = util_last_bit(vi->bindings_valid);
   struct pan_ptr ptr;

   VkResult result = panvk_per_arch(meta_get_copy_desc_job)(
      cmdbuf, vs_desc_info, &cmdbuf->state.gfx.desc_state, vs_desc_state,
      num_vbs * pan_size(ATTRIBUTE_BUFFER) * 2, &ptr);
   if (result != VK_SUCCESS)
      return result;

   if (ptr.cpu) {
      util_dynarray_append(&batch->jobs, ptr.cpu);
   }

   draw->jobs.vertex_copy_desc = ptr;
   return VK_SUCCESS;
}

static VkResult
panvk_draw_prepare_fs_copy_desc_job(struct panvk_cmd_buffer *cmdbuf,
                                    struct panvk_draw_data *draw)
{
   const struct panvk_shader_desc_info *fs_desc_info =
      &cmdbuf->state.gfx.fs.shader->desc_info;
   struct panvk_shader_desc_state *fs_desc_state = &cmdbuf->state.gfx.fs.desc;
   struct panvk_batch *batch = cmdbuf->cur_batch;
   struct pan_ptr ptr;

   VkResult result = panvk_per_arch(meta_get_copy_desc_job)(
      cmdbuf, fs_desc_info, &cmdbuf->state.gfx.desc_state,
      fs_desc_state, 0, &ptr);
   if (result != VK_SUCCESS)
      return result;

   if (ptr.cpu) {
      util_dynarray_append(&batch->jobs, ptr.cpu);
   }

   draw->jobs.frag_copy_desc = ptr;
   return VK_SUCCESS;
}
#endif

static VkResult
panvk_cmd_prepare_draw_link_shaders(struct panvk_cmd_buffer *cmd)
{
#if PAN_ARCH != 9
   struct panvk_cmd_graphics_state *gfx = &cmd->state.gfx;

   if (!gfx_state_dirty(cmd, VS) && !gfx_state_dirty(cmd, FS))
      return VK_SUCCESS;

   const struct panvk_shader_variant *vs =
      get_hw_vs(cmd);
   const struct panvk_shader_variant *fs =
      panvk_shader_only_variant(get_fs(cmd));

   VkResult result =
      panvk_per_arch(link_shaders)(&cmd->desc_pool, vs, fs, &gfx->link);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return result;
   }

#endif
   return VK_SUCCESS;
}

#if PAN_ARCH == 9
/* LOCAL (Valkyrie V5): keep each batch inside its tiler heap on v9 JM.
 *
 * On Valhall the tiler heap holds the polygon lists and every vertex packet
 * the MALLOC_VERTEX jobs allocate (position + varyings), so a batch needs
 * heap space roughly linear in the vertices it shades. The heap is a fixed
 * 128 MiB grow-on-fault BO; panfrost has no JM tiler-OOM recovery
 * (incremental rendering), so a batch past the end makes the vertex/tiler
 * job fault with status=OOM and the render pass is lost (or silently
 * incomplete). Measured on the G77 (fdinfo resident, one heap): one draw
 * of 512K points took ~150 MiB of heap (non-indexed) and ~400 MiB
 * (indexed), i.e. up to ~780 bytes per vertex; GT4 batches stay under
 * 4 MiB.
 *
 * So direct draws are charged a conservative estimate. A draw that does not
 * fit in what is left of the batch's budget closes the batch first (the
 * same in-pass split prepare_draw() does at the job-index limit), and a
 * single draw larger than the whole budget is cut into instance or vertex
 * ranges where that does not change the result (never with a per-instance
 * attribute divisor other than 1). Indirect draws cannot be
 * estimated and are not charged. */
#define PANVK_JM_HEAP_BYTES_PER_VERTEX 1024

static uint64_t
jm_heap_budget(const struct panvk_cmd_buffer *cmdbuf)
{
   const struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);

   return pan_kmod_bo_size(dev->tiler_heap->bo) / 4 * 3;
}

static uint32_t
jm_heap_layers(const struct panvk_cmd_buffer *cmdbuf)
{
   uint32_t view_mask = cmdbuf->state.gfx.render.view_mask;

   return MAX2(view_mask ? util_bitcount(view_mask)
                         : cmdbuf->state.gfx.render.layer_count,
               1);
}

static uint64_t
jm_heap_bytes_per_vertex(const struct panvk_cmd_buffer *cmdbuf)
{
   const struct panvk_shader_variant *vs = get_hw_vs(cmdbuf);
   uint32_t varyings = vs ? vs->info.varyings.formats.generic_size_B : 0;

   return (uint64_t)(PANVK_JM_HEAP_BYTES_PER_VERTEX + 16 + varyings) *
          jm_heap_layers(cmdbuf);
}

/* Vertex invocations (vertices x instances) one batch can take. */
static uint64_t
jm_heap_max_vertices(const struct panvk_cmd_buffer *cmdbuf)
{
   return jm_heap_budget(cmdbuf) / jm_heap_bytes_per_vertex(cmdbuf);
}

/* LOCAL (Valkyrie, RP4-72): vertex invocations of the rasterization draw of
 * a direct GS draw of count API vertices x instances: max_indices per input
 * primitive for every GS shape (poly_gs_rast_vertices() x
 * poly_gs_rast_instances()), in 64 bits. Without a GS, the API invocations. */
static uint64_t
jm_draw_heap_vertices(const struct panvk_cmd_buffer *cmdbuf,
                      enum mesa_prim prim, uint32_t count, uint32_t instances)
{
   const struct panvk_shader *gs = cmdbuf->state.gfx.gs.shader;

   /* LOCAL (Valkyrie, RP4-93): a tessellation draw is charged a fixed share
    * of the budget (jm_tess_rast_vertices()), whatever its API size. */
   if (cmdbuf->state.gfx.tes.shader)
      return 0;

   if (!gs)
      return (uint64_t)count * instances;

   return (uint64_t)gs->gs_info.max_indices *
          u_decomposed_prims_for_vertices(prim, MIN2(count, INT32_MAX)) *
          instances;
}

/* LOCAL (Valkyrie, RP4-72): what an indirect GS draw is charged (its output
 * is only known on the GPU): 1/64 of the budget, so at most 64 of them share
 * a batch. */
static uint64_t
jm_gs_indirect_rast_vertices(const struct panvk_cmd_buffer *cmdbuf)
{
   return MAX2(jm_heap_max_vertices(cmdbuf) / 64, 1);
}

/* LOCAL (Valkyrie, RP4-72): poly heap bytes one batch's GS draws may take
 * (estimated, see jm_gs_poly_est()). The heap is reset once per batch, so a
 * batch past this closes; what the estimate misses (indirect draws) is
 * caught on the GPU: an allocation that does not fit drops the draw
 * (poly_heap_try_alloc_offs()). */
static uint64_t
jm_poly_budget(const struct panvk_cmd_buffer *cmdbuf)
{
   const struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);

   return dev->poly_heap.buffer->bo->size / 4 * 3;
}

/* LOCAL (Valkyrie, RP4-93): tiler heap bytes charged per tessellated index
 * (VALK_TESS_BPI overrides it, for measurements) and the indices a batch's
 * tessellation draws may emit: half the batch's tiler heap budget (the
 * share charged once, see panvk_batch::jm_tess_reserved). */
#define JM_TESS_TILER_B_PER_INDEX 64

static uint64_t
jm_tess_max_indices(const struct panvk_cmd_buffer *cmdbuf)
{
   static int bpi = -1;
   if (bpi < 0) {
      const char *e = getenv("VALK_TESS_BPI");
      bpi = e ? MAX2(atoi(e), 1) : JM_TESS_TILER_B_PER_INDEX;
   }
   return jm_heap_budget(cmdbuf) / 2 / bpi;
}

/* Whether a draw can be cut into instance ranges: a per-instance attribute
 * with a divisor other than 1 reads element firstInstance +
 * (instance - firstInstance) / divisor, which a new firstInstance changes. */
static bool
jm_draw_instance_split_ok(const struct panvk_cmd_buffer *cmdbuf)
{
   const struct vk_vertex_input_state *vi =
      cmdbuf->vk.dynamic_graphics_state.vi;

   u_foreach_bit(b, vi->bindings_valid) {
      if (vi->bindings[b].input_rate == VK_VERTEX_INPUT_RATE_INSTANCE &&
          vi->bindings[b].divisor != 1)
         return false;
   }
   return true;
}

/* Whether a direct draw of count vertices/indices can be cut into vertex
 * ranges of *step (plus *overlap shared vertices) without changing what is
 * drawn: list and strip topologies only, no primitive restart, no geometry
 * shader reading gl_PrimitiveIDIn, and no fragment shader reading
 * gl_PrimitiveID (it would restart at zero in each range). */
static bool
jm_draw_vertex_split(const struct panvk_cmd_buffer *cmdbuf, bool indexed,
                     uint64_t max_vertices, uint32_t *step,
                     uint32_t *overlap)
{
   const struct vk_input_assembly_state *ia =
      &cmdbuf->vk.dynamic_graphics_state.ia;
   uint32_t prim_size = 1;

   *overlap = 0;
   switch (ia->primitive_topology) {
   case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
      break;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
      prim_size = 2;
      break;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
      prim_size = 3;
      break;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
      prim_size = 4;
      break;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
      prim_size = 6;
      break;
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
      *overlap = 1;
      break;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
      /* Even range starts keep the winding of every triangle. */
      prim_size = 2;
      *overlap = 2;
      break;
   default:
      return false;
   }

   if (indexed && ia->primitive_restart_enable)
      return false;

   /* LOCAL (Valkyrie, RP4-72): a GS that does not read gl_PrimitiveIDIn
    * sees the same primitives in ranges; max_vertices then counts API
    * vertices (see the CmdDraw split). */
   if (cmdbuf->state.gfx.gs.shader &&
       cmdbuf->state.gfx.gs.shader->gs_info.reads_primitive_id)
      return false;

   const struct panvk_shader_variant *fs =
      cmdbuf->state.gfx.fs.shader
         ? panvk_shader_only_variant(cmdbuf->state.gfx.fs.shader)
         : NULL;
   if (fs && fs->info.fs.reads_primitive_id)
      return false;

   if (max_vertices <= *overlap + prim_size)
      return false;

   uint64_t s = MIN2(max_vertices, 1u << 30) - *overlap;
   *step = s - s % prim_size;
   return *step > 0;
}
#endif

static unsigned padded_vertex_count(struct panvk_cmd_buffer *cmdbuf,
                                    uint32_t vertex_count,
                                    uint32_t instance_count);

#if PAN_ARCH == 9
/* LOCAL (Valkyrie): geometry shaders on the v9 job manager.
 *
 * Same scheme as the CSF path (libpoly, src/poly): the vertex shader runs as
 * a compute job (PANVK_VS_VARIANT_SW) writing its outputs to memory, the GS
 * runs as a compute job (PANVK_GS_VARIANT_MAIN) per input primitive, and the
 * GS rasterization variant is the hardware vertex shader of a regular IDVS
 * draw. The three jobs are chained through dependency 1 in the vertex/tiler
 * job chain. Direct draws without primitive restart go through
 * jm_launch_gs(); indirect draws (one per command of a multi-draw) and direct
 * draws with primitive restart go through jm_draw_gs_indirect(). Multiview
 * runs the whole sequence once per view (jm_gs_per_view()).
 */
/* LOCAL (Valkyrie, RP4-93): the stage the GS reads: the SW VS, or behind
 * tessellation the TES compute variant (run over the tessellator's indices,
 * as Honeykrisp). */
static const struct panvk_shader_variant *
jm_pre_gs_variant(const struct panvk_cmd_buffer *cmdbuf)
{
   return cmdbuf->state.gfx.tes.shader
             ? panvk_sw_vs_variant(cmdbuf->state.gfx.tes.shader)
             : panvk_sw_vs_variant(cmdbuf->state.gfx.vs.shader);
}

static struct panvk_shader_desc_state *
jm_pre_gs_desc(struct panvk_cmd_buffer *cmdbuf)
{
   return cmdbuf->state.gfx.tes.shader ? &cmdbuf->state.gfx.tes.desc
                                       : &cmdbuf->state.gfx.vs.desc;
}

/* LOCAL (Valkyrie, RP4-93): the descriptors of a compute-emulated stage
 * (GS, TCS, TES): driver set (dummy sampler, dynamic buffers) and resource
 * table. */
static VkResult
prepare_stage_desc(struct panvk_cmd_buffer *cmdbuf,
                   const struct panvk_shader *gs,
                   struct panvk_shader_desc_state *gs_desc_state,
                   bool stage_dirty)
{
   if (!gs) {
      memset(gs_desc_state, 0, sizeof(*gs_desc_state));
      return VK_SUCCESS;
   }

   if (!stage_dirty && !gfx_state_dirty(cmdbuf, DESC_STATE))
      return VK_SUCCESS;

   const struct panvk_shader_desc_info *desc_info = &gs->desc_info;
   const struct panvk_descriptor_state *desc_state =
      &cmdbuf->state.gfx.desc_state;
   uint32_t desc_count = desc_info->dyn_bufs.count + 1;

   struct pan_ptr driver_set = panvk_cmd_alloc_dev_mem(
      cmdbuf, desc, desc_count * PANVK_DESCRIPTOR_SIZE, PANVK_DESCRIPTOR_SIZE);
   struct panvk_opaque_desc *descs = driver_set.cpu;

   if (!driver_set.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   /* Dummy sampler always comes first */
   pan_cast_and_pack(&descs[0], SAMPLER, cfg) {
      cfg.clamp_integer_array_indices = false;
   }

   panvk_per_arch(cmd_fill_dyn_bufs)(
      desc_state, desc_info, (struct mali_buffer_packed *)(&descs[1]));

   gs_desc_state->driver_set.dev_addr = driver_set.gpu;
   gs_desc_state->driver_set.size = desc_count * PANVK_DESCRIPTOR_SIZE;
   gfx_state_set_dirty(cmdbuf, DESC_STATE);

   return panvk_per_arch(cmd_prepare_shader_res_table)(
      cmdbuf, desc_state, desc_info, gs_desc_state, 1);
}

static VkResult
prepare_gs_desc(struct panvk_cmd_buffer *cmdbuf)
{
   return prepare_stage_desc(cmdbuf, cmdbuf->state.gfx.gs.shader,
                             &cmdbuf->state.gfx.gs.desc,
                             gfx_state_dirty(cmdbuf, GS));
}

/* LOCAL (Valkyrie, RP4-71): transform feedback.
 *
 * libpoly does the capture: the GS rasterization variant stores the
 * captured outputs, the pre-GS program (1 thread, before the GS main)
 * clamps the primitive counts to the buffer space, bumps the offsets and the
 * query counters. A VS-only pipeline gets libpoly's passthrough GS while
 * XFB or an XFB query is active (jm_xfb_bind_gs()). Per draw:
 *
 *   SW VS -> [GS count -> prefix sum] -> pre-GS -> GS main -> rast draw
 *
 * The pre-GS program of a draw waits on the previous job of the batch that
 * touches the offsets (batch->jm_xfb_last_job): the previous draw's pre-GS
 * program, a Begin/End counter copy, a byte-count kernel. Batches run in
 * order, so this only matters inside a batch.
 */
static bool
jm_xfb_query_active(const struct panvk_cmd_buffer *cmdbuf)
{
   const uint64_t *q = cmdbuf->state.gfx.xfb.query;
   return q[0] || q[1] || q[2] || q[3];
}

static struct panvk_batch *
jm_xfb_batch(struct panvk_cmd_buffer *cmdbuf)
{
   if (!cmdbuf->cur_batch)
      panvk_per_arch(cmd_open_batch)(cmdbuf);
   return cmdbuf->cur_batch;
}

/* 64 zeroed bytes: [0, 16) offsets of unbound/inactive buffers (stay 0, no
 * primitive fits a 0-byte buffer), [32, 40) sink of unused counters. */
static uint64_t
jm_xfb_scratch(struct panvk_cmd_buffer *cmdbuf)
{
   if (!cmdbuf->state.gfx.xfb.scratch) {
      struct pan_ptr mem = panvk_cmd_alloc_dev_mem(cmdbuf, desc, 64, 16);
      if (!mem.gpu)
         return 0;
      memset(mem.cpu, 0, 64);
      cmdbuf->state.gfx.xfb.scratch = mem.gpu;
   }
   return cmdbuf->state.gfx.xfb.scratch;
}

/* Bind the GS the draw uses: the application's, or the passthrough GS of
 * the bound VS while its outputs are captured or counted. */
static VkResult
jm_xfb_bind_gs(struct panvk_cmd_buffer *cmdbuf, enum mesa_prim prim)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   struct panvk_cmd_graphics_state *gfx = &cmdbuf->state.gfx;
   const struct panvk_shader *gs = gfx->gs.api_shader;
   struct panvk_shader *vs = (struct panvk_shader *)gfx->vs.shader;

   /* LOCAL (Valkyrie, RP4-93): behind tessellation the passthrough GS
    * stands after the TES, whose primitives it takes. */
   if (gfx->tes.shader) {
      vs = (struct panvk_shader *)gfx->tes.shader;
      prim = jm_tess_prim(jm_tess_info(cmdbuf));
   }

   if (!gs && vs && vs->xfb.info &&
       (gfx->xfb.active || jm_xfb_query_active(cmdbuf))) {
      gs = panvk_per_arch(xfb_passthrough_gs)(dev, vs, u_decomposed_prim(prim));
      if (!gs) {
         vk_command_buffer_set_error(&cmdbuf->vk,
                                     VK_ERROR_OUT_OF_HOST_MEMORY);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
   } else if (!gs && vs) {
      /* LOCAL (Valkyrie, RP4-90): fillModeNonSolid, see
       * panvk_per_arch(polymode_passthrough_gs)(). One compare for FILL. */
      const struct vk_dynamic_graphics_state *dyn =
         &cmdbuf->vk.dynamic_graphics_state;
      if (unlikely(dyn->rs.polygon_mode != VK_POLYGON_MODE_FILL) &&
          u_reduced_prim(prim) == MESA_PRIM_TRIANGLES &&
          vs->variants[PANVK_VS_VARIANT_SW].bin_size) {
         /* Front-facing is a > 0 (CCW) or a < 0 (CW), a = window-space
          * area; a > 0 <=> (det < 0) != (viewport y flipped). So the sign
          * of det of a front face is negative iff CCW == !flip. */
         const bool flip = dyn->vp.viewport_count &&
                           dyn->vp.viewports[0].height < 0;
         const bool ccw =
            dyn->rs.front_face == VK_FRONT_FACE_COUNTER_CLOCKWISE;
         const bool front_neg = ccw != flip;
         uint8_t cull_det = 0;
         if (dyn->rs.cull_mode & VK_CULL_MODE_FRONT_BIT)
            cull_det |= front_neg ? 2 : 1;
         if (dyn->rs.cull_mode & VK_CULL_MODE_BACK_BIT)
            cull_det |= front_neg ? 1 : 2;
         gs = panvk_per_arch(polymode_passthrough_gs)(
            dev, vs, dyn->rs.polygon_mode == VK_POLYGON_MODE_POINT ? 2 : 1,
            cull_det);
         if (!gs) {
            vk_command_buffer_set_error(&cmdbuf->vk,
                                        VK_ERROR_OUT_OF_HOST_MEMORY);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         }
      }
   }

   if (gfx->gs.shader != gs) {
      gfx->gs.shader = gs;
      gfx_state_set_dirty(cmdbuf, GS);
      gfx_state_set_dirty(cmdbuf, GS_PUSH_UNIFORMS);
   }

   return VK_SUCCESS;
}

/* Does this GS draw run the count/pre-GS programs? */
static bool
jm_pgq_active(const struct panvk_cmd_buffer *cmdbuf)
{
   const uint64_t *q = cmdbuf->state.gfx.xfb.pgq;
   return q[0] || q[1] || q[2] || q[3];
}

static bool
jm_gs_needs_pre(const struct panvk_cmd_buffer *cmdbuf,
                const struct panvk_shader *gs)
{
   return gs->gs_info.xfb || jm_xfb_query_active(cmdbuf) ||
          jm_pgq_active(cmdbuf);
}

/* VK_EXT_primitives_generated_query for draws without a GS (only stream 0
 * gets primitives). Direct draws are counted on the CPU and added at End;
 * indirect draws and direct draws with primitive restart by
 * panlib_jm_pgq_draws. With a GS (the application's or the passthrough),
 * libpoly's pre-GS program counts, see jm_xfb_fill_gp(). */
static void
jm_pgq_draw(struct panvk_cmd_buffer *cmdbuf, const struct panvk_draw_info *draw)
{
   struct panvk_cmd_graphics_state *gfx = &cmdbuf->state.gfx;
   const uint64_t counter = gfx->xfb.pgq[0];

   if (!counter || gfx->gs.shader)
      return;

   const uint32_t view_count =
      gfx->render.view_mask ? util_bitcount(gfx->render.view_mask) : 1;
   const bool restart = draw->index.index_size && draw->index.restart_enable;

   if (!draw->indirect.buffer_dev_addr && !restart) {
      gfx->xfb.pgq_direct +=
         (uint64_t)u_decomposed_prims_for_vertices(draw->prim,
                                                   draw->vertex.count) *
         draw->instance.count * view_count;
      return;
   }

   uint64_t cmd = draw->indirect.buffer_dev_addr;
   uint32_t stride = draw->indirect.stride;
   if (!cmd) {
      struct pan_ptr c = panvk_cmd_alloc_dev_mem(
         cmdbuf, desc, sizeof(VkDrawIndexedIndirectCommand), 16);
      if (!c.gpu) {
         vk_command_buffer_set_error(&cmdbuf->vk,
                                     VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
      *(VkDrawIndexedIndirectCommand *)c.cpu = (VkDrawIndexedIndirectCommand){
         .indexCount = draw->vertex.count,
         .instanceCount = draw->instance.count,
         .firstIndex = draw->index.offset / draw->index.index_size,
      };
      cmd = c.gpu;
      stride = 0;
   }

   struct panvk_batch *batch = jm_xfb_batch(cmdbuf);
   /* Ordered after the earlier counter updates (vtc_indep, see
    * CmdBeginQueryIndexedEXT). */
   batch->no_frag_dep = false;
   struct panvk_precomp_ctx precomp_ctx = panvk_per_arch(precomp_cs)(cmdbuf);
   const struct panlib_jm_pgq_draws_args args = {
      .counter = counter,
      .cmd = cmd,
      .cmd_stride = stride,
      .max_draw_count = MAX2(draw->indirect.draw_count, 1),
      .draw_count_buffer = draw->indirect.count_buffer_dev_addr,
      .index_buffer = draw->index.buffer_dev_addr,
      .index_buffer_size_el =
         draw->index.index_size
            ? draw->index.buffer_size / draw->index.index_size : 0,
      .index_size = draw->index.index_size,
      .restart = restart,
      .view_count = view_count,
      .prim = draw->prim,
   };
   panlib_jm_pgq_draws_struct(
      &precomp_ctx, panlib_1d_with_jm_deps(1, batch->jm_xfb_last_job, 0),
      PANLIB_BARRIER_NONE, args);
   batch->jm_xfb_last_job = batch->vtc_jc.job_index;
}

static VkResult
jm_xfb_fill_gp(struct panvk_cmd_buffer *cmdbuf,
               struct poly_geometry_params *gp, const struct poly_gs_info *gsi,
               bool indirect)
{
   const struct panvk_cmd_graphics_state *gfx = &cmdbuf->state.gfx;
   const uint64_t scratch = jm_xfb_scratch(cmdbuf);
   if (!scratch)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   for (unsigned i = 0; i < 4; i++) {
      if (gfx->xfb.active && gfx->xfb.addr[i] && gfx->xfb.offsets) {
         gp->xfb_base_original[i] = gfx->xfb.addr[i];
         gp->xfb_size[i] = gfx->xfb.size[i];
         gp->xfb_offs_ptrs[i] = gfx->xfb.offsets + i * sizeof(uint32_t);
      } else {
         gp->xfb_base_original[i] = scratch;
         gp->xfb_size[i] = 0;
         gp->xfb_offs_ptrs[i] = scratch + i * sizeof(uint32_t);
      }
   }

   /* A stream counted by both an XFB stream query and a primitives
    * generated query counts into pgq_tmp, see jm_launch_gs_pre(). */
   cmdbuf->state.gfx.xfb.pgq_tmp = 0;
   for (unsigned i = 0; i < 4; i++) {
      if (gfx->xfb.query[i] && gfx->xfb.pgq[i]) {
         struct pan_ptr t = panvk_cmd_alloc_dev_mem(cmdbuf, desc, 32, 16);
         if (!t.gpu)
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
         memset(t.cpu, 0, 32);
         cmdbuf->state.gfx.xfb.pgq_tmp = t.gpu;
         break;
      }
   }

   for (unsigned i = 0; i < 4; i++) {
      const uint64_t q = gfx->xfb.query[i];
      const uint64_t pgq = gfx->xfb.pgq[i];
      gp->xfb_prims_generated_counter[i] = q ? q : scratch + 32;
      gp->prims_generated_counter[i] =
         q && pgq ? gfx->xfb.pgq_tmp + i * sizeof(uint64_t) :
         q        ? q + 8 :
         pgq      ? pgq : scratch + 32;
      gp->xfb_overflow[i] = scratch + 32;
   }
   gp->xfb_any_overflow = scratch + 32;

   gp->count_buffer_stride = gsi->count_words * 4;
   if (!gsi->prefix_sum && gp->count_buffer_stride) {
      struct pan_ptr c = panvk_cmd_alloc_dev_mem(cmdbuf, desc, 16, 16);
      if (!c.gpu)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      memset(c.cpu, 0, 16);
      gp->count_buffer = c.gpu;
   } else if (gsi->prefix_sum && !indirect) {
      const uint32_t size =
         MAX2(gp->input_primitives * gp->count_buffer_stride, 4);
      struct pan_ptr c = panvk_cmd_alloc_dev_mem(cmdbuf, desc, size, 16);
      if (!c.gpu)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      gp->count_buffer = c.gpu;
   }

   return VK_SUCCESS;
}

/* Extra vertices of VS output memory: IDVS shades vertex IDs in groups of
 * 4 (RP4-22), and the GS rasterization shader of a lane past the end of the
 * draw re-runs the GS of an input primitive past the end, which reads up to
 * a few VS output vertices past the end of the buffer.
 */
#define JM_GS_VS_OUT_PAD_VERTICES 64

/* LOCAL (Valkyrie, RP4-72): the largest buffer a direct GS draw allocates
 * (SW VS outputs, GS index buffer). */
#define JM_GS_DIRECT_MAX_B (1ull << 30)

/* LOCAL (Valkyrie, RP4-72): whether a direct GS draw (no primitive restart)
 * of vertex_count x instance_count fits jm_prepare_poly()'s buffers and
 * libpoly's 32-bit rasterization counts. Sizes in 64 bits: with
 * maxGeometryShaderInvocations 127 max_indices can reach ~48K, and the
 * 32-bit products wrapped to small allocations the GS then wrote past. A draw
 * that does not fit is skipped (with a warning, once). */
static bool
jm_gs_direct_fits(const struct panvk_cmd_buffer *cmdbuf,
                  const struct panvk_draw_info *draw)
{
   const struct panvk_shader *gs = cmdbuf->state.gfx.gs.shader;
   const struct poly_gs_info *gsi = &gs->gs_info;
   const struct panvk_shader_variant *vs =
      panvk_sw_vs_variant(cmdbuf->state.gfx.vs.shader);
   const uint64_t inst = draw->instance.count;
   const uint64_t prims =
      u_decomposed_prims_for_vertices(draw->prim, draw->vertex.count);
   const uint64_t vb =
      ((uint64_t)draw->vertex.count * inst + JM_GS_VS_OUT_PAD_VERTICES) *
      util_bitcount64(vs->info.outputs_written) * 16;
   const uint64_t rast = (uint64_t)gsi->max_indices * prims * inst;
   const uint64_t ib = rast * MAX2(poly_gs_index_size(gsi->shape), 1);

   if (draw->vertex.count <= INT32_MAX && prims * inst <= UINT32_MAX &&
       rast <= UINT32_MAX && vb <= JM_GS_DIRECT_MAX_B &&
       ib <= JM_GS_DIRECT_MAX_B)
      return true;

   static bool warned;
   if (!warned) {
      warned = true;
      mesa_logw("panvk: skipping a geometry shader draw too large for the "
                "GS buffers (%u vertices, %u instances, %u max indices)",
                draw->vertex.count, draw->instance.count, gsi->max_indices);
   }
   return false;
}

static VkResult
jm_prepare_poly(struct panvk_cmd_buffer *cmdbuf,
                const struct panvk_draw_info *draw)
{
   /* Indirect: the counts, the index buffer offset and the VS output buffer
    * (heap) come from panlib_jm_gs_setup_indirect. */
   const bool indirect = draw->indirect.buffer_dev_addr != 0;
   const struct panvk_shader *gs = cmdbuf->state.gfx.gs.shader;
   const struct panvk_shader_variant *vs =
      jm_pre_gs_variant(cmdbuf);
   const struct poly_gs_info *gsi = &gs->gs_info;
   const uint32_t wg_size[3] = {1, 1, 1};

   /* Behind tessellation, keep the tessellation parameters (RP4-93). */
   memset(&cmdbuf->state.gfx.poly.vp, 0, sizeof(cmdbuf->state.gfx.poly.vp));
   memset(&cmdbuf->state.gfx.poly.gp, 0, sizeof(cmdbuf->state.gfx.poly.gp));
   cmdbuf->state.gfx.poly.vp_addr = 0;
   cmdbuf->state.gfx.poly.gp_addr = 0;
   if (!cmdbuf->state.gfx.tes.shader) {
      memset(&cmdbuf->state.gfx.poly.tp, 0, sizeof(cmdbuf->state.gfx.poly.tp));
      cmdbuf->state.gfx.poly.tp_addr = 0;
   }

   struct poly_vertex_params *vp = &cmdbuf->state.gfx.poly.vp;
   poly_vertex_params_init(vp, vs->info.outputs_written, wg_size);

   /* The index size is needed by the SW VS for indirect draws too; the
    * setup kernel only fills the buffer address and range. */
   vp->index_size_B = draw->index.index_size;

   if (draw->index.index_size && !indirect) {
      /* JM keeps the index offset in bytes, libpoly wants elements. */
      uint32_t range_el = draw->index.buffer_size / draw->index.index_size;
      uint32_t offset_el = draw->index.offset / draw->index.index_size;
      vp->index_size_B = draw->index.index_size;
      vp->index_buffer = poly_index_buffer(draw->index.buffer_dev_addr,
                                           range_el, offset_el,
                                           draw->index.index_size,
                                           PAN_SHADER_OOB_ADDRESS);
      vp->index_buffer_range_el = poly_index_buffer_range_el(range_el,
                                                             offset_el);
   }

   if (!indirect) {
      poly_vertex_params_set_draw(vp, draw->vertex.count,
                                  draw->instance.count);

      /* 64 bits: jm_gs_direct_fits() bounds it. */
      const uint64_t vb_size =
         ((uint64_t)draw->vertex.count * draw->instance.count +
          JM_GS_VS_OUT_PAD_VERTICES) *
         util_bitcount64(vs->info.outputs_written) * 16;
      struct pan_ptr vb = panvk_cmd_alloc_dev_mem(cmdbuf, desc, vb_size, 16);
      if (vb_size && !vb.gpu)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;

      /* No outputs: point at the sink to trap the (undefined) reads. */
      vp->output_buffer = vb_size ? vb.gpu : PAN_SHADER_OOB_ADDRESS;
   }

   struct pan_ptr vp_mem =
      panvk_cmd_upload_dev_mem(cmdbuf, desc, vp, sizeof(*vp), 8);
   if (!vp_mem.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   cmdbuf->state.gfx.poly.vp_addr = vp_mem.gpu;

   struct poly_geometry_params *gp = &cmdbuf->state.gfx.poly.gp;
   poly_geometry_params_init(gp, draw->prim, wg_size);
   if (indirect) {
      if (gsi->shape != POLY_GS_SHAPE_DYNAMIC_INDEXED)
         gp->draw.index_count =
            poly_gs_rast_vertices(gsi->shape, gsi->max_indices, 1, 0);
   } else {
      poly_geometry_params_set_draw(gp, draw->prim, gsi->shape,
                                    gsi->max_indices, draw->vertex.count,
                                    draw->instance.count);
   }

   if (gsi->shape == POLY_GS_SHAPE_DYNAMIC_INDEXED && !indirect) {
      struct pan_ptr ib = panvk_cmd_alloc_dev_mem(
         cmdbuf, desc,
         (uint64_t)MAX2(gp->draw.index_count, 1) *
            poly_gs_index_size(gsi->shape),
         poly_gs_index_size(gsi->shape));
      if (!ib.gpu)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;

      gp->output_index_buffer = ib.gpu;
   } else if (gsi->shape == POLY_GS_SHAPE_STATIC_INDEXED) {
      struct pan_ptr ib = panvk_cmd_upload_dev_mem(
         cmdbuf, desc, gsi->topology,
         gsi->max_indices * poly_gs_index_size(gsi->shape),
         poly_gs_index_size(gsi->shape));
      if (!ib.gpu)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;

      gp->output_index_buffer = ib.gpu;
   }

   if (jm_gs_needs_pre(cmdbuf, gs)) {
      VkResult result = jm_xfb_fill_gp(cmdbuf, gp, gsi, indirect);
      if (result != VK_SUCCESS)
         return result;
   }

   struct pan_ptr gp_mem =
      panvk_cmd_upload_dev_mem(cmdbuf, desc, gp, sizeof(*gp), 8);
   if (!gp_mem.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   cmdbuf->state.gfx.poly.gp_addr = gp_mem.gpu;
   gfx_state_set_dirty(cmdbuf, VS_PUSH_UNIFORMS);
   gfx_state_set_dirty(cmdbuf, GS_PUSH_UNIFORMS);
   return VK_SUCCESS;
}

/* Emit (not yet add to the job chain) a compute job running a
 * graphics-stage compute variant (SW VS, GS main) with 1x1x1 workgroups over
 * grid; grid is patched on the GPU for indirect draws. Returns a null job
 * on error (and the command buffer is put in the error state). */
static struct pan_ptr
jm_emit_gfx_cs(struct panvk_cmd_buffer *cmdbuf,
               const struct panvk_shader_variant *cs,
               const struct panvk_shader_desc_state *cs_desc_state,
               const uint32_t grid[3], uint64_t *push_uniforms_out)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   struct pan_ptr push_uniforms;

   VkResult result = panvk_per_arch(cmd_prepare_gfx_push_uniforms)(
      cmdbuf, cs, &push_uniforms, 1);
   if (result != VK_SUCCESS)
      return (struct pan_ptr){0};

   struct pan_ptr job = panvk_cmd_alloc_desc(cmdbuf, COMPUTE_JOB);
   if (!job.gpu)
      return (struct pan_ptr){0};

   if (push_uniforms_out)
      *push_uniforms_out = push_uniforms.gpu;

   util_dynarray_append(&batch->jobs, job.cpu);

   assert(cs->info.wls_size == 0);
   batch->tlsinfo.tls.size = MAX2(cs->info.tls_size, batch->tlsinfo.tls.size);

   pan_section_pack(job.cpu, COMPUTE_JOB, PAYLOAD, cfg) {
      cfg.workgroup_size_x = cs->cs.local_size.x;
      cfg.workgroup_size_y = cs->cs.local_size.y;
      cfg.workgroup_size_z = cs->cs.local_size.z;
      cfg.workgroup_count_x = grid[0];
      cfg.workgroup_count_y = grid[1];
      cfg.workgroup_count_z = grid[2];

      cfg.compute.resources = cs_desc_state->res_table;
      cfg.compute.thread_storage = batch->tls.gpu;
      cfg.compute.shader = panvk_priv_mem_dev_addr(cs->spd);
      cfg.compute.fau = push_uniforms.gpu;
      cfg.compute.fau_count = cs->fau.total_count;
      cfg.compute.attribute_offset = 0;

      /* Merged 1x1x1 workgroups of a task that spans several rows get the
       * wrong Y ID on G77 (dEQP-VK.geometry.instanced.draw_N_instances_*
       * read instance 0's data for every instance with Z tasks, pass with
       * merging off or with X/Y tasks). Rows as tasks keep merging along X;
       * a single-row grid keeps Z tasks so it still spreads over cores. */
      cfg.allow_merging_workgroups = cs->info.cs.allow_merging_workgroups;
      cfg.task_increment = 1;
      cfg.task_axis = (grid[1] > 1 || grid[2] > 1) ? MALI_TASK_AXIS_Y
                                                    : MALI_TASK_AXIS_Z;
   }

   return job;
}

/* Add a compute job of jm_emit_gfx_cs(). Returns the job index, 0 on error. */
static unsigned
jm_launch_gfx_cs2(struct panvk_cmd_buffer *cmdbuf,
                  const struct panvk_shader_variant *cs,
                  const struct panvk_shader_desc_state *cs_desc_state,
                  const uint32_t grid[3], unsigned dep, unsigned dep2)
{
   struct pan_ptr job = jm_emit_gfx_cs(cmdbuf, cs, cs_desc_state, grid, NULL);
   if (!job.gpu)
      return 0;

   return pan_jc_add_job(&cmdbuf->cur_batch->vtc_jc, MALI_JOB_TYPE_COMPUTE,
                         false, false, dep, dep2, &job, false);
}

static unsigned
jm_launch_gfx_cs(struct panvk_cmd_buffer *cmdbuf,
                 const struct panvk_shader_variant *cs,
                 const struct panvk_shader_desc_state *cs_desc_state,
                 const uint32_t grid[3], unsigned dep)
{
   return jm_launch_gfx_cs2(cmdbuf, cs, cs_desc_state, grid, dep, 0);
}

/* LOCAL (Valkyrie, RP4-71): the XFB/query programs of a GS draw after its
 * SW VS (job *dep): [count (count_job, emitted NOT_STARTED by indirect
 * draws, else launched over grid)] -> [prefix sum] -> pre-GS. Returns false
 * on error. */
static bool
jm_launch_gs_pre(struct panvk_cmd_buffer *cmdbuf, const uint32_t grid[3],
                 struct pan_ptr *count_job, unsigned *dep)
{
   const struct panvk_shader *gs = cmdbuf->state.gfx.gs.shader;
   const struct poly_gs_info *gsi = &gs->gs_info;
   const struct panvk_shader_variant *count = panvk_count_gs_variant(gs);
   const struct panvk_shader_variant *pre = panvk_pre_gs_variant(gs);
   struct panvk_batch *batch = cmdbuf->cur_batch;
   unsigned job = *dep;

   /* The counters and offsets are updated in order across batches: no
    * vtc_indep (see CmdBeginQueryIndexedEXT). */
   batch->no_frag_dep = false;

   if (gsi->count_words && count->bin_size) {
      if (count_job && count_job->gpu) {
         util_dynarray_append(&batch->jobs, count_job->cpu);
         job = pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_NOT_STARTED,
                              false, false, job, 0, count_job, false);
      } else if (!count_job && grid[0] && grid[1]) {
         job = jm_launch_gfx_cs(cmdbuf, count, &cmdbuf->state.gfx.gs.desc,
                                grid, job);
         if (!job)
            return false;
      }
   }

   if (gsi->prefix_sum) {
      struct panvk_precomp_ctx precomp_ctx = panvk_per_arch(precomp_cs)(cmdbuf);
      const struct panlib_jm_prefix_sum_geom_args args = {
         .p = cmdbuf->state.gfx.poly.gp_addr,
      };
      panlib_jm_prefix_sum_geom_struct(&precomp_ctx,
                                       panlib_1d_with_jm_deps(1, job, 0),
                                       PANLIB_BARRIER_NONE, args);
      job = batch->vtc_jc.job_index;
   }

   static const uint32_t one[3] = {1, 1, 1};
   job = jm_launch_gfx_cs2(cmdbuf, pre, &cmdbuf->state.gfx.gs.desc, one, job,
                           batch->jm_xfb_last_job);
   if (!job)
      return false;

   const uint64_t tmp = cmdbuf->state.gfx.xfb.pgq_tmp;
   if (tmp) {
      const uint64_t *xq = cmdbuf->state.gfx.xfb.query;
      const uint64_t *pq = cmdbuf->state.gfx.xfb.pgq;
      struct panvk_precomp_ctx precomp_ctx = panvk_per_arch(precomp_cs)(cmdbuf);
      const struct panlib_jm_pgq_accum_args args = {
         .tmp = tmp,
         .xfbq0 = xq[0] ? xq[0] + 8 : 0, .xfbq1 = xq[1] ? xq[1] + 8 : 0,
         .xfbq2 = xq[2] ? xq[2] + 8 : 0, .xfbq3 = xq[3] ? xq[3] + 8 : 0,
         .pgq0 = pq[0], .pgq1 = pq[1], .pgq2 = pq[2], .pgq3 = pq[3],
      };
      panlib_jm_pgq_accum_struct(&precomp_ctx,
                                 panlib_1d_with_jm_deps(1, job, 0),
                                 PANLIB_BARRIER_NONE, args);
      job = batch->vtc_jc.job_index;
   }

   batch->jm_xfb_last_job = job;
   *dep = job;
   return true;
}

/* Run the SW VS and the GS of a direct draw and turn *draw into the draw of
 * the GS rasterization shader. *dep is the job to wait on on entry and the
 * job the IDVS jobs must wait on on return. Returns false if there is
 * nothing to draw or on error.
 */
/* LOCAL (Valkyrie, RP4-71): pipeline statistics, see panlib_jm_draw_stats()
 * and the PIPELINE_STATISTICS case of CmdBeginQueryIndexedEXT. */
#define JM_STAT(cmdbuf, s)                                                     \
   panvk_cmd_jm_stat_addr(cmdbuf, VK_QUERY_PIPELINE_STATISTIC_##s##_BIT)

/* Input assembly, VS and (without a GS) clipping counts of draw_count
 * commands at cmds, stride bytes apart. */
static void
jm_draw_stats(struct panvk_cmd_buffer *cmdbuf, uint64_t cmds,
              uint32_t draw_count, uint32_t stride, enum mesa_prim prim)
{
   if (!cmdbuf->state.jm_stats.addr)
      return;

   /* The XFB passthrough GS is not an API GS: such a draw counts as one
    * without a GS (clipping from the draw parameters). */
   const bool gs = cmdbuf->state.gfx.gs.api_shader != NULL;
   const struct panlib_jm_draw_stats_args args = {
      .ia_vertices = JM_STAT(cmdbuf, INPUT_ASSEMBLY_VERTICES),
      .ia_primitives = JM_STAT(cmdbuf, INPUT_ASSEMBLY_PRIMITIVES),
      .vs_invocations = JM_STAT(cmdbuf, VERTEX_SHADER_INVOCATIONS),
      .c_primitives = gs ? 0 : JM_STAT(cmdbuf, CLIPPING_PRIMITIVES),
      .c_invocations = gs ? 0 : JM_STAT(cmdbuf, CLIPPING_INVOCATIONS),
      .cmd = cmds,
      .draw_count = draw_count,
      .stride_el = stride / 4,
      .prim = prim,
   };

   if (!args.ia_vertices && !args.ia_primitives && !args.vs_invocations &&
       !args.c_primitives && !args.c_invocations)
      return;

   /* A barrier: the adds of two statistics jobs never overlap, and the
    * write jobs that zeroed the reports are done. */
   struct panvk_precomp_ctx precomp_ctx = panvk_per_arch(precomp_cs)(cmdbuf);
   panlib_jm_draw_stats_struct(&precomp_ctx, panlib_1d(1),
                               PANLIB_BARRIER_JM_BARRIER, args);
   /* Across batches too: no vtc_indep (as the XFB/PGQ counters). */
   if (cmdbuf->cur_batch)
      cmdbuf->cur_batch->no_frag_dep = false;
}

static void
jm_draw_stats_direct(struct panvk_cmd_buffer *cmdbuf,
                     const struct panvk_draw_data *draw)
{
   if (!cmdbuf->state.jm_stats.addr)
      return;

   const uint32_t cmd[2] = {draw->info.vertex.count,
                            draw->info.instance.count};
   uint64_t cmds = panvk_cmd_upload_dev_mem(cmdbuf, desc, cmd, sizeof(cmd),
                                            4).gpu;
   if (cmds)
      jm_draw_stats(cmdbuf, cmds, 1, sizeof(cmd), draw->info.prim);
}

/* Does this GS draw add GS statistics? Only an API GS: XFB's passthrough GS
 * is counted by jm_draw_stats() as a draw without a GS. */
static bool
jm_gs_stats_active(const struct panvk_cmd_buffer *cmdbuf)
{
   return cmdbuf->state.jm_stats.addr && cmdbuf->state.gfx.gs.api_shader &&
          cmdbuf->state.gfx.gs.shader == cmdbuf->state.gfx.gs.api_shader;
}

/* GS invocations/primitives and clipping counts of a GS draw, after the GS
 * wrote the rasterization draw (gp->draw) and its index buffer (rast). */
static void
jm_gs_stats(struct panvk_cmd_buffer *cmdbuf, const struct panvk_draw_info *rast)
{
   if (!jm_gs_stats_active(cmdbuf))
      return;

   const struct panvk_shader *gs = cmdbuf->state.gfx.gs.shader;
   const struct panlib_jm_gs_stats_args args = {
      .gp = cmdbuf->state.gfx.poly.gp_addr,
      .gs_invocations = JM_STAT(cmdbuf, GEOMETRY_SHADER_INVOCATIONS),
      .gs_primitives = JM_STAT(cmdbuf, GEOMETRY_SHADER_PRIMITIVES),
      .c_primitives = JM_STAT(cmdbuf, CLIPPING_PRIMITIVES),
      .c_invocations = JM_STAT(cmdbuf, CLIPPING_INVOCATIONS),
      .index_buffer = rast->index.buffer_dev_addr,
      .index_buffer_range_el =
         rast->index.index_size
            ? rast->index.buffer_size / rast->index.index_size
            : 0,
      .invocations = MAX2(gs->gs_info.invocations, 1),
      .mode = gs->gs_info.mode,
   };

   if (!args.gs_invocations && !args.gs_primitives && !args.c_primitives &&
       !args.c_invocations)
      return;

   struct panvk_precomp_ctx precomp_ctx = panvk_per_arch(precomp_cs)(cmdbuf);
   panlib_jm_gs_stats_struct(
      &precomp_ctx, panlib_1d(1), PANLIB_BARRIER_JM_BARRIER, args,
      rast->index.index_size != 0,
      rast->index.index_size ? util_logbase2(rast->index.index_size) : 0);
   if (cmdbuf->cur_batch) /* see jm_draw_stats() */
      cmdbuf->cur_batch->no_frag_dep = false;
}

static bool
jm_launch_gs(struct panvk_cmd_buffer *cmdbuf, struct panvk_draw_data *draw,
             unsigned *dep)
{
   const struct panvk_shader *gs = cmdbuf->state.gfx.gs.shader;
   const struct poly_gs_info *gsi = &gs->gs_info;
   const struct poly_geometry_params *gp = &cmdbuf->state.gfx.poly.gp;
   const struct poly_vertex_params *vp = &cmdbuf->state.gfx.poly.vp;
   const struct panvk_shader_variant *vs =
      panvk_sw_vs_variant(cmdbuf->state.gfx.vs.shader);
   const struct panvk_shader_variant *main = panvk_main_gs_variant(gs);
   unsigned job = *dep;

   const uint32_t vs_grid[3] = {vp->grid[0], vp->grid[1], vp->grid[2]};
   const uint32_t gs_grid[3] = {gp->grid[0], gp->grid[1], gp->grid[2]};

   if (vs->bin_size && vs_grid[0] && vs_grid[1]) {
      job = jm_launch_gfx_cs(cmdbuf, vs, &cmdbuf->state.gfx.vs.desc,
                             vs_grid, job);
      if (!job)
         return false;
   }

   if (jm_gs_needs_pre(cmdbuf, gs) &&
       !jm_launch_gs_pre(cmdbuf, gs_grid, NULL, &job))
      return false;

   if (main->bin_size && gs_grid[0] && gs_grid[1]) {
      job = jm_launch_gfx_cs(cmdbuf, main, &cmdbuf->state.gfx.gs.desc,
                             gs_grid, job);
      if (!job)
         return false;
   }

   struct panvk_draw_info rast = {
      .instance.count = gp->draw.instance_count,
      .prim = gsi->mode,
   };

   if (poly_gs_indexed(gsi->shape)) {
      const uint32_t isz = poly_gs_index_size(gsi->shape);
      rast.index.buffer_dev_addr = gp->output_index_buffer;
      rast.index.buffer_size = (uint64_t)gp->draw.index_count * isz;
      rast.index.index_size = isz;
      rast.index.offset = gp->draw.first_index * isz;
      rast.index.restart_enable = true;
      rast.vertex.count = gp->draw.index_count;
   } else {
      rast.vertex.count = gp->draw.vertex_count;
      rast.vertex.base = gp->draw.first_vertex;
   }

   draw->info = rast;
   draw->vertex_range = rast.vertex.count;
   /* LOCAL (Valkyrie, RP4-71): instanced IDVS needs each instance on its
    * own position cache lines (padded_vertex_count()); with 3 vertices per
    * instance (static per-primitive GS shapes) lanes of neighbouring
    * instances mixed up, which XFB of triangle strips showed
    * (dEQP-VK.transform_feedback.simple.winding_triangle_strip_12). */
   draw->padded_vertex_count =
      padded_vertex_count(cmdbuf, rast.vertex.count, rast.instance.count);

   /* LOCAL (Valkyrie, RP4-71): after the GS, a barrier job. */
   if (jm_gs_stats_active(cmdbuf)) {
      jm_gs_stats(cmdbuf, &rast);
      job = 0;
   }

   *dep = job;
   if (!rast.vertex.count || !rast.instance.count)
      return false;

   /* The rasterization shader has its own draw parameters. */
   panvk_per_arch(cmd_prepare_draw_sysvals)(
      cmdbuf, &draw->info, panvk_shader_only_variant(get_fs(cmdbuf)));
   gfx_state_set_dirty(cmdbuf, VS_PUSH_UNIFORMS);

   return true;
}

/* Multiview with a GS: the SW VS, the GS and the rasterization draw all see
 * gl_ViewIndex, so run the whole sequence once per view, each copy with
 * its own buffers and the view index in the layer_id sysval (read by the
 * compute jobs too, whose FAUs are emitted before prepare_draw_layer()).
 * The rasterization draw of each copy is issued for its view only. */
static void
jm_gs_per_view(struct panvk_cmd_buffer *cmdbuf, struct panvk_draw_data *draw,
               void (*draw_fn)(struct panvk_cmd_buffer *,
                               struct panvk_draw_data *))
{
   u_foreach_bit(v, cmdbuf->state.gfx.render.view_mask) {
      struct panvk_draw_data one = *draw;
      one.jm_views = BITFIELD_BIT(v);
      cmdbuf->state.gfx.sysvals.layer_id = v;
      gfx_state_set_dirty(cmdbuf, VS_PUSH_UNIFORMS);
      gfx_state_set_dirty(cmdbuf, GS_PUSH_UNIFORMS);
      draw_fn(cmdbuf, &one);
   }
}
#endif

#if PAN_ARCH == 9
static void jm_merge_record_draw(struct panvk_cmd_buffer *cmdbuf);
static void jm_merge_pv_split(struct panvk_cmd_buffer *cmdbuf);
#endif

static VkResult
prepare_draw(struct panvk_cmd_buffer *cmdbuf, struct panvk_draw_data *draw)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   const struct panvk_shader_variant *vs =
      get_hw_vs(cmdbuf);
   struct panvk_shader_desc_state *vs_desc_state = &cmdbuf->state.gfx.vs.desc;
   struct panvk_shader_desc_state *fs_desc_state = &cmdbuf->state.gfx.fs.desc;
   struct panvk_descriptor_state *desc_state = &cmdbuf->state.gfx.desc_state;
   const struct vk_rasterization_state *rs =
      &cmdbuf->vk.dynamic_graphics_state.rs;
   VkResult result;
   const struct panvk_shader_variant *fs =
      panvk_shader_only_variant(get_fs(cmdbuf));

#if PAN_ARCH == 9
   /* Before the splits below, so they and the recording see the new batch. */
   jm_merge_pv_split(cmdbuf);
   batch = cmdbuf->cur_batch;
#endif

   /* There are only 16 bits in the descriptor for the job ID. Each job has a
    * pilot shader dealing with descriptor copies, and we need one
    * <vertex,tiler> pair per draw.
    */
   /* LOCAL (Valkyrie): a v9 draw also adds helper jobs (index range, indirect
    * and GS setup, SW VS, GS) besides one IDVS job per layer; multi-draw
    * indirect makes long chains likely, so keep a margin for them. */
   if (batch->vtc_jc.job_index + 32 +
          (4 * cmdbuf->state.gfx.render.layer_count) >=
       UINT16_MAX) {
      panvk_per_arch(cmd_close_batch)(cmdbuf);
      batch = panvk_per_arch(cmd_open_batch)(cmdbuf);
   }

#if PAN_ARCH == 9
   /* Direct draws only (is_indirect_draw() also covers direct indexed
    * draws, whose vertex.count is the index count). LOCAL (Valkyrie,
    * RP4-72): a GS draw is charged what its rasterization draw shades
    * (jm_rast_vertices, set by the GS paths for direct and indirect GS
    * draws), not the API vertices, which can be far fewer. */
   const bool gs_draw = cmdbuf->state.gfx.gs.shader != NULL ||
                        cmdbuf->state.gfx.tes.shader != NULL; /* RP4-93 */
   if ((gs_draw ? draw->jm_rast_vertices != 0
                : !draw->info.indirect.buffer_dev_addr) &&
       !rs->rasterizer_discard_enable) {
      uint64_t est = (gs_draw ? draw->jm_rast_vertices
                              : (uint64_t)draw->info.vertex.count *
                                   draw->info.instance.count) *
                     jm_heap_bytes_per_vertex(cmdbuf);

      if (batch->jm_heap_est &&
          batch->jm_heap_est + est > jm_heap_budget(cmdbuf)) {
         panvk_per_arch(cmd_close_batch)(cmdbuf);
         batch = panvk_per_arch(cmd_open_batch)(cmdbuf);
      }
      batch->jm_heap_est += est;
   }

   /* LOCAL (Valkyrie, RP4-72): the same for the poly heap, which is reset
    * once per batch (cmd_init_poly_heap()). */
   if (draw->jm_poly_est) {
      if (batch->jm_poly_est &&
          batch->jm_poly_est + draw->jm_poly_est > jm_poly_budget(cmdbuf)) {
         panvk_per_arch(cmd_close_batch)(cmdbuf);
         batch = panvk_per_arch(cmd_open_batch)(cmdbuf);
      }
      batch->jm_poly_est += draw->jm_poly_est;
   }

   /* LOCAL (Valkyrie, RP4-93): the same for the tessellated indices of
    * direct tessellation draws, so the GPU-side cap of the prefix sum
    * (jm_tess_heap_limit()) does not drop draws. */
   if (draw->jm_tess_idx_est) {
      if (batch->jm_tess_indices &&
          batch->jm_tess_indices + draw->jm_tess_idx_est >
             jm_tess_max_indices(cmdbuf)) {
         panvk_per_arch(cmd_close_batch)(cmdbuf);
         batch = panvk_per_arch(cmd_open_batch)(cmdbuf);
      }
      batch->jm_tess_indices += draw->jm_tess_idx_est;
   }

   /* LOCAL (Valkyrie, valkyrie-60): record the draw in the batch it lands
    * in, after the splits above (see jm_merge_record_draw()). */
   jm_merge_record_draw(cmdbuf);

   /* LOCAL (Valkyrie, valkyrie-perf): a lazy fragment -> pre-rasterization
    * dependency becomes real for the first draw whose vertex or geometry
    * work can see what the earlier fragment jobs wrote, see
    * panvk_cmd_buffer::state.jm_vs_frag_dep. The geometry path (and its
    * software vertex shader) always counts. */
   if (cmdbuf->state.jm_vs_frag_dep &&
       (cmdbuf->state.gfx.gs.shader || cmdbuf->state.gfx.tes.shader ||
        vs->info.reads_ordered_mem ||
        vs->info.writes_global)) {
      batch->no_frag_dep = false;
      cmdbuf->state.jm_vs_frag_dep = false;
      VALK_STAT_ADD(dep_lazy_resolved, 1);
   }
#endif

   if (fs_user_dirty(cmdbuf)) {
      result = panvk_cmd_prepare_draw_link_shaders(cmdbuf);
      if (result != VK_SUCCESS)
         return result;
   }

   if (cmdbuf->state.gfx.vk_meta) {
      /* vk_meta doesn't care about the provoking vertex mode, we should use
       * the same mode that the application uses. */
      set_provoking_vertex_mode(cmdbuf, U_TRISTATE_UNSET);
   } else {
      enum u_tristate first_provoking_vertex = u_tristate_make(
         cmdbuf->vk.dynamic_graphics_state.rs.provoking_vertex ==
         VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT);
      set_provoking_vertex_mode(cmdbuf, first_provoking_vertex);
   }

   if (!rs->rasterizer_discard_enable) {
      ASSERTED const struct pan_fb_layout *fb =
         &cmdbuf->state.gfx.render.fb.layout;
      uint32_t *nr_samples = &cmdbuf->state.gfx.render.fb.nr_samples;
      uint32_t rasterization_samples =
         cmdbuf->vk.dynamic_graphics_state.ms.rasterization_samples;

      /* If there's no attachment, and the FB descriptor hasn't been allocated
       * yet, we patch nr_samples to match rasterization_samples, otherwise, we
       * make sure those two numbers match. */
      if (!batch->fb.desc.gpu && !cmdbuf->state.gfx.render.bound_attachments) {
         assert(rasterization_samples > 0);
         *nr_samples = rasterization_samples;
      } else {
         assert(rasterization_samples == *nr_samples);
      }

      /* In case we already emitted tiler/framebuffer descriptors, we ensure
       * that the sample count didn't change
       * XXX: This currently can happen in case we resume a render pass with no
       * attachements and without any draw as the FBD is emitted when suspending.
       */
      assert(fb->sample_count == 0 ||
             fb->sample_count == cmdbuf->state.gfx.render.fb.nr_samples);

      result = panvk_per_arch(cmd_alloc_fb_desc)(cmdbuf);
      if (result != VK_SUCCESS)
         return result;
   }

   panvk_per_arch(cmd_select_tile_size)(cmdbuf);

   result = panvk_per_arch(cmd_alloc_tls_desc)(cmdbuf, true);
   if (result != VK_SUCCESS)
      return result;

   const struct panvk_shader_desc_info *vs_desc_info =
      &cmdbuf->state.gfx.vs.shader->desc_info;
   const struct panvk_shader_desc_info *fs_desc_info =
      fs ? &cmdbuf->state.gfx.fs.shader->desc_info : NULL;

   uint32_t used_set_mask =
      vs_desc_info->used_set_mask | (fs ? fs_desc_info->used_set_mask : 0);
   if (cmdbuf->state.gfx.gs.shader)
      used_set_mask |= cmdbuf->state.gfx.gs.shader->desc_info.used_set_mask;
   /* LOCAL (Valkyrie, RP4-93) */
   if (cmdbuf->state.gfx.tcs.shader)
      used_set_mask |= cmdbuf->state.gfx.tcs.shader->desc_info.used_set_mask;
   if (cmdbuf->state.gfx.tes.shader)
      used_set_mask |= cmdbuf->state.gfx.tes.shader->desc_info.used_set_mask;

   if (gfx_state_dirty(cmdbuf, DESC_STATE) || gfx_state_dirty(cmdbuf, VS) ||
       gfx_state_dirty(cmdbuf, GS) || gfx_state_dirty(cmdbuf, FS) ||
       gfx_state_dirty(cmdbuf, TCS) || gfx_state_dirty(cmdbuf, TES)) {
      result = panvk_per_arch(cmd_prepare_push_descs)(cmdbuf, desc_state,
                                                      used_set_mask);
      if (result != VK_SUCCESS)
         return result;
   }

#if PAN_ARCH == 9
   prepare_vi(cmdbuf);

   if (vs_desc_dirty(cmdbuf)) {
      result = prepare_vs_driver_set(cmdbuf);
      if (result != VK_SUCCESS)
         return result;

      result = panvk_per_arch(cmd_prepare_shader_res_table)(
         cmdbuf, desc_state, vs_desc_info, vs_desc_state, 1);
      if (result != VK_SUCCESS)
         return result;
   }

   result = prepare_gs_desc(cmdbuf);
   if (result != VK_SUCCESS)
      return result;

   /* LOCAL (Valkyrie, RP4-93) */
   result = prepare_stage_desc(cmdbuf, cmdbuf->state.gfx.tcs.shader,
                               &cmdbuf->state.gfx.tcs.desc,
                               gfx_state_dirty(cmdbuf, TCS));
   if (result != VK_SUCCESS)
      return result;
   result = prepare_stage_desc(cmdbuf, cmdbuf->state.gfx.tes.shader,
                               &cmdbuf->state.gfx.tes.desc,
                               gfx_state_dirty(cmdbuf, TES));
   if (result != VK_SUCCESS)
      return result;
#else
   if (gfx_state_dirty(cmdbuf, DESC_STATE) || gfx_state_dirty(cmdbuf, VS)) {
      result = panvk_per_arch(cmd_prepare_shader_desc_tables)(
         cmdbuf, desc_state, vs_desc_info, false, vs_desc_state);
      if (result != VK_SUCCESS)
         return result;

      result = panvk_per_arch(cmd_prepare_dyn_ssbos)(
         cmdbuf, desc_state, vs_desc_info, vs_desc_state);
      if (result != VK_SUCCESS)
         return result;
   }
#endif

   /* This allocates and initializes the image table, which we need before we
    * can copy descriptors.
    */
   panvk_draw_prepare_attributes(cmdbuf, draw);

#if PAN_ARCH != 9
   if (gfx_state_dirty(cmdbuf, DESC_STATE) || gfx_state_dirty(cmdbuf, VS)) {
      result = panvk_draw_prepare_vs_copy_desc_job(cmdbuf, draw);
      if (result != VK_SUCCESS)
         return result;
   }
#endif

   if (gfx_state_dirty(cmdbuf, DESC_STATE) || gfx_state_dirty(cmdbuf, FS)) {
      if (fs == NULL) {
         /* No need to setup the FS desc tables if the FS is not executed. */
         memset(fs_desc_state, 0, sizeof(*fs_desc_state));
      } else {
#if PAN_ARCH == 9
         result = prepare_fs_driver_set(cmdbuf);
         if (result != VK_SUCCESS)
            return result;

         result = panvk_per_arch(cmd_prepare_shader_res_table)(
            cmdbuf, desc_state, fs_desc_info, fs_desc_state, 1);
         if (result != VK_SUCCESS)
            return result;
#else
         result = panvk_per_arch(cmd_prepare_shader_desc_tables)(
            cmdbuf, desc_state, fs_desc_info, true, fs_desc_state);
         if (result != VK_SUCCESS)
            return result;

         result = panvk_per_arch(cmd_prepare_dyn_ssbos)(
            cmdbuf, desc_state, fs_desc_info, fs_desc_state);
         if (result != VK_SUCCESS)
            return result;

         result = panvk_draw_prepare_fs_copy_desc_job(cmdbuf, draw);
         if (result != VK_SUCCESS)
            return result;
#endif
      }
   }

   draw->tls = batch->tls.gpu;
   draw->fb = batch->fb.desc.gpu;

   result = panvk_draw_prepare_fs_rsd(cmdbuf, draw);
   if (result != VK_SUCCESS)
      return result;

   batch->tlsinfo.tls.size = MAX3(vs->info.tls_size, fs ? fs->info.tls_size : 0,
                                  batch->tlsinfo.tls.size);
#if PAN_ARCH == 9
   if (cmdbuf->state.gfx.gs.shader) {
      const struct panvk_shader *gs = cmdbuf->state.gfx.gs.shader;
      batch->tlsinfo.tls.size =
         MAX3(panvk_sw_vs_variant(cmdbuf->state.gfx.vs.shader)->info.tls_size,
              panvk_main_gs_variant(gs)->info.tls_size,
              batch->tlsinfo.tls.size);
   }
   /* LOCAL (Valkyrie, RP4-93) */
   if (cmdbuf->state.gfx.tes.shader) {
      batch->tlsinfo.tls.size =
         MAX3(panvk_sw_vs_variant(cmdbuf->state.gfx.vs.shader)->info.tls_size,
              panvk_sw_vs_variant(cmdbuf->state.gfx.tes.shader)->info.tls_size,
              batch->tlsinfo.tls.size);
      if (cmdbuf->state.gfx.tcs.shader)
         batch->tlsinfo.tls.size = MAX2(
            panvk_shader_only_variant(cmdbuf->state.gfx.tcs.shader)
               ->info.tls_size,
            batch->tlsinfo.tls.size);
   }
#endif

   panvk_per_arch(cmd_prepare_draw_sysvals)(cmdbuf, &draw->info, fs);

   /* Viewport emission requires up-to-date {scale,offset}.z for min/max Z,
    * so we need to call it after calling cmd_prepare_draw_sysvals(), but
    * viewports are the same for all layers, so we only emit when layer_id=0.
    */
#if PAN_ARCH == 9
   result = prepare_vp(cmdbuf);
#else
   result = panvk_draw_prepare_viewport(cmdbuf, draw);
#endif
   if (result != VK_SUCCESS)
      return result;

   return VK_SUCCESS;
}

static VkResult
prepare_draw_layer(struct panvk_cmd_buffer *cmdbuf,
                   struct panvk_draw_data *draw, uint32_t layer)
{
   const struct panvk_shader_variant *vs =
      get_hw_vs(cmdbuf);
   const struct panvk_shader_variant *fs =
      panvk_shader_only_variant(get_fs(cmdbuf));
   VkResult result;

   result = panvk_draw_prepare_varyings(cmdbuf, draw);
   if (result != VK_SUCCESS)
      return result;

   draw->info.layer_id = layer;
#if PAN_ARCH == 9
   /* Only vertex shaders of multiview pipelines read it (gl_ViewIndex of this
    * copy of the draw); the FAUs of both stages are emitted per layer below.
    */
   cmdbuf->state.gfx.sysvals.layer_id = layer;
#else
   if (draw->info.layer_id > 0) {
      cmdbuf->state.gfx.sysvals.layer_id = draw->info.layer_id;
      gfx_state_set_dirty(cmdbuf, FS_PUSH_UNIFORMS);
   }
#endif

   struct pan_ptr vs_push_uniforms;
   result = panvk_per_arch(cmd_prepare_gfx_push_uniforms)(
      cmdbuf, vs, &vs_push_uniforms, 1);
   if (result != VK_SUCCESS)
      return result;
   cmdbuf->state.gfx.hw_vs.push_uniforms = vs_push_uniforms.gpu;

   if (fs) {
      struct pan_ptr fs_push_uniforms;
      result = panvk_per_arch(cmd_prepare_gfx_push_uniforms)(
         cmdbuf, fs, &fs_push_uniforms, 1);
      if (result != VK_SUCCESS)
         return result;
      cmdbuf->state.gfx.fs.push_uniforms = fs_push_uniforms.gpu;
   }

   result = panvk_draw_prepare_tiler_context(cmdbuf, draw);
   if (result != VK_SUCCESS)
      return result;

   if (vs->info.vs.idvs) {
      result = panvk_draw_prepare_idvs_job(cmdbuf, draw);
      if (result != VK_SUCCESS)
         return result;
#if PAN_ARCH != 9
   } else {
      result = panvk_draw_prepare_vertex_job(cmdbuf, draw);
      if (result != VK_SUCCESS)
         return result;

      bool needs_tiling =
         !cmdbuf->vk.dynamic_graphics_state.rs.rasterizer_discard_enable ||
         cmdbuf->state.gfx.occlusion_query.mode !=
            MALI_OCCLUSION_MODE_DISABLED;

      if (needs_tiling) {
         result = panvk_draw_prepare_tiler_job(cmdbuf, draw);
         if (result != VK_SUCCESS)
            return result;
      }
   }
#else
   } else {
      /* Memory-allocated IDVS is required on Valhall */
      assert(!"IDVS is required on Valhall");
   }
#endif

   return VK_SUCCESS;
}

#if PAN_ARCH == 9
static uint64_t
hw_vs_sysval_addr(const struct panvk_cmd_buffer *cmdbuf,
                  const struct panvk_shader_variant *vs, uint32_t offset)
{
   return cmdbuf->state.gfx.hw_vs.push_uniforms +
          shader_remapped_sysval_offset(vs, offset);
}

/* LOCAL (Valkyrie, vertexPipelineStoresAndAtomics on v9): for an indexed draw
 * of a vertex shader that writes memory, queue a compute job that widens
 * vs.vertex_range_min/max in the current push uniforms (the CPU wrote the
 * empty range) to the vertex IDs the draw uses. cmd_addr points to the
 * draw's VkDrawIndexedIndirectCommand, indices to the index buffer that
 * cmd->firstIndex is relative to, index_count_max bounds cmd->indexCount.
 * Returns the job index to depend on, or dep if no job was needed. */
static unsigned
panvk_draw_add_index_range_job(struct panvk_cmd_buffer *cmdbuf,
                               const struct panvk_shader_variant *vs,
                               const struct panvk_draw_data *draw,
                               uint64_t cmd_addr, uint64_t indices,
                               uint32_t index_count_max, unsigned dep)
{
   if (!draw->info.index.index_size || !panvk_vs_needs_index_range(vs) ||
       !index_count_max)
      return dep;

   const uint32_t wg_count = DIV_ROUND_UP(index_count_max, 64 * 1024);
   assert(wg_count <= 65536);

   const struct panlib_draw_index_range_helper_args args = {
      .cmd = cmd_addr,
      .indices = indices,
      .vertex_range_min_sysval = hw_vs_sysval_addr(
         cmdbuf, vs, sysval_offset(graphics, vs.vertex_range_min)),
      .vertex_range_max_sysval = hw_vs_sysval_addr(
         cmdbuf, vs, sysval_offset(graphics, vs.vertex_range_max)),
   };

   struct panvk_precomp_ctx precomp_ctx = panvk_per_arch(precomp_cs)(cmdbuf);
   panlib_draw_index_range_helper_struct(
      &precomp_ctx, panlib_1d_with_jm_deps(wg_count, dep, 0),
      PANLIB_BARRIER_NONE, args,
      util_logbase2(draw->info.index.index_size),
      draw->info.index.restart_enable);

   return cmdbuf->cur_batch->vtc_jc.job_index;
}
#endif

#if PAN_ARCH == 9
static void jm_draw_gs_indirect(struct panvk_cmd_buffer *cmdbuf,
                                struct panvk_draw_data *draw);

/* Whether a direct indexed draw needs the vertex guard index range job
 * (panvk_draw_add_index_range_job()); if so, *cmd is the CPU-written
 * VkDrawIndexedIndirectCommand it reads, 0 on allocation failure. */
static bool
jm_index_range_cmd(struct panvk_cmd_buffer *cmdbuf,
                   const struct panvk_shader_variant *vs,
                   const struct panvk_draw_data *draw, uint64_t *cmd)
{
   *cmd = 0;
   if (!draw->info.index.index_size || !panvk_vs_needs_index_range(vs))
      return false;

   gfx_state_set_dirty(cmdbuf, VS_PUSH_UNIFORMS);

   struct pan_ptr cmd_mem = panvk_cmd_alloc_dev_mem(
      cmdbuf, desc, sizeof(VkDrawIndexedIndirectCommand), 8);
   if (!cmd_mem.gpu)
      return true;

   *(VkDrawIndexedIndirectCommand *)cmd_mem.cpu =
      (VkDrawIndexedIndirectCommand){
         .indexCount = draw->info.vertex.count,
         .instanceCount = draw->info.instance.count,
         .firstIndex = 0,
         .vertexOffset = draw->info.vertex.base,
         .firstInstance = draw->info.instance.base,
      };
   *cmd = cmd_mem.gpu;
   return true;
}
#endif

#if PAN_ARCH == 9
/* LOCAL (Valkyrie, valkyrie-perf2): render-pass merge, see
 * panvk_cmd_buffer::state.jm_merge. */
#define JM_MERGE_Z_BIT  BITFIELD_BIT(MAX_RTS)
#define JM_MERGE_S_BIT  BITFIELD_BIT(MAX_RTS + 1)

static bool
jm_merge_att_sig(const VkRenderingAttachmentInfo *att,
                 struct panvk_jm_merge_att *out)
{
   if (!att || att->imageView == VK_NULL_HANDLE)
      return true;

   if (att->resolveMode != VK_RESOLVE_MODE_NONE)
      return false;

   vk_foreach_struct_const(stype, ext, att->pNext) {
      if (stype != VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_FLAGS_INFO_KHR)
         return false;
      out->att_flags =
         ((const VkRenderingAttachmentFlagsInfoKHR *)ext)->flags;
   }

   out->view = att->imageView;
   out->layout = att->imageLayout;
   out->load = att->loadOp;
   out->store = att->storeOp;
   return true;
}

/* Fills sig and returns true if a pass with this rendering info can be
 * merged with the pass before or after it: one layer, no multiview, no
 * resolves, nothing chained we do not compare. */
static bool
jm_merge_sig(const struct panvk_cmd_buffer *cmdbuf,
             const VkRenderingInfo *info, struct panvk_jm_merge_sig *sig)
{
   memset(sig, 0, sizeof(*sig));

   if (PANVK_DEBUG(NO_RP_MERGE) ||
       cmdbuf->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       info->pNext || info->layerCount != 1 || info->viewMask ||
       info->colorAttachmentCount > MAX_RTS ||
       (info->flags &
        ~(VK_RENDERING_LOCAL_READ_CONCURRENT_ACCESS_CONTROL_BIT_KHR |
          VK_RENDERING_ENABLE_LEGACY_DITHERING_BIT_EXT)))
      return false;

   sig->area = info->renderArea;
   sig->flags = info->flags;
   sig->color_count = info->colorAttachmentCount;

   for (uint32_t i = 0; i < info->colorAttachmentCount; i++) {
      if (!jm_merge_att_sig(&info->pColorAttachments[i], &sig->att[i]))
         return false;
   }

   if (!jm_merge_att_sig(info->pDepthAttachment, &sig->att[MAX_RTS]) ||
       !jm_merge_att_sig(info->pStencilAttachment, &sig->att[MAX_RTS + 1]))
      return false;

   /* A pass without attachments takes its sample count from its first draw
    * (rasterizationSamples, see prepare_draw()); two such passes may use
    * different counts, so they never merge. */
   for (uint32_t i = 0; i < ARRAY_SIZE(sig->att); i++) {
      if (sig->att[i].view != VK_NULL_HANDLE)
         return true;
   }
   return false;
}

/* CmdBeginRendering: continue the batch the previous pass left open if this
 * pass renders to the same attachments, loads all of them, and the previous
 * pass stored all of them. */
static bool
jm_merge_try(struct panvk_cmd_buffer *cmdbuf, const VkRenderingInfo *info)
{
   struct panvk_cmd_buffer_jm_merge_state *m = &cmdbuf->state.jm_merge;
   struct panvk_jm_merge_sig sig;

   if (!m->open || !m->sig_valid || !cmdbuf->cur_batch ||
       !jm_merge_sig(cmdbuf, info, &sig))
      return false;

   if (sig.area.offset.x != m->sig.area.offset.x ||
       sig.area.offset.y != m->sig.area.offset.y ||
       sig.area.extent.width != m->sig.area.extent.width ||
       sig.area.extent.height != m->sig.area.extent.height ||
       sig.flags != m->sig.flags || sig.color_count != m->sig.color_count)
      return false;

   for (uint32_t i = 0; i < ARRAY_SIZE(sig.att); i++) {
      const struct panvk_jm_merge_att *a = &sig.att[i], *b = &m->sig.att[i];

      if (a->view != b->view || a->layout != b->layout ||
          a->att_flags != b->att_flags)
         return false;

      if (a->view && (a->load != VK_ATTACHMENT_LOAD_OP_LOAD ||
                      b->store != VK_ATTACHMENT_STORE_OP_STORE))
         return false;
   }

   m->open = false;
   m->copy_window = false;
   m->copy_done = false;
   m->merged = true;
   m->pv_carried = true;
   m->written_prev |= m->written_cur;
   m->written_cur = 0;
   m->sig = sig;
   cmdbuf->state.gfx.render.flags = info->flags;
   VALK_STAT_ADD(rp_merges, 1);
   return true;
}

struct jm_merge_att_mem {
   const struct vk_image *image;
   uint64_t lo, hi;
};

/* Can this draw read an attachment that an earlier pass of the merged batch
 * wrote? Only reads through texture descriptors of the bound sets can be
 * checked; anything else (storage/global loads, descriptor buffers, sets
 * that may still change, a GS, descriptors of unknown views) counts as yes. */
static bool
jm_merge_draw_hazard(struct panvk_cmd_buffer *cmdbuf, uint32_t written)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   const struct panvk_rendering_state *render = &cmdbuf->state.gfx.render;
   const struct panvk_descriptor_state *desc_state =
      &cmdbuf->state.gfx.desc_state;
   const struct panvk_shader_variant *vs = get_hw_vs(cmdbuf);
   const struct panvk_shader_variant *fs =
      cmdbuf->state.gfx.fs.shader
         ? panvk_shader_only_variant(cmdbuf->state.gfx.fs.shader)
         : NULL;
   bool tex = false;

   if (cmdbuf->state.gfx.gs.shader)
      return true;

   const struct panvk_shader_variant *shaders[] = {vs, fs};
   for (unsigned i = 0; i < ARRAY_SIZE(shaders); i++) {
      if (!shaders[i])
         continue;
      if (shaders[i]->info.reads_untracked_mem ||
          shaders[i]->info.writes_global)
         return true;
      tex |= shaders[i]->info.reads_ordered_mem;
   }

   if (!tex)
      return false;

   if (desc_state->active_model != PANVK_DESCRIPTOR_MODEL_SETS)
      return true;

   /* Written attachments: the image, and the address range of its bytes,
    * so a sampled image that aliases the attachment's memory (another
    * vk_image) counts too. */
   struct jm_merge_att_mem atts[MAX_RTS + 2];
   unsigned n = 0;
   u_foreach_bit(b, written) {
      const struct panvk_image_view *iview =
         b < MAX_RTS ? render->color_attachments.iviews[b]
         : b == MAX_RTS ? render->z_attachment.iview
                        : render->s_attachment.iview;
      if (!iview)
         continue;
      atts[n].image = iview->vk.image;
      panvk_image_bound_range(
         container_of(iview->vk.image, struct panvk_image, vk), &atts[n].lo,
         &atts[n].hi);
      n++;
   }

   if (!n)
      return false;

   bool hazard = false;
   simple_mtx_lock(&dev->view_map.lock);
   if (!dev->view_map.ht)
      hazard = true;

   for (unsigned s = 0; s < MAX_SETS && !hazard; s++) {
      const struct panvk_descriptor_set *set = desc_state->sets[s];
      if (!set || !set->desc_count)
         continue;

      /* Push sets have no layout once written, and are never updated
       * after bind. */
      bool push = set == desc_state->push_sets[s];
      if (!set->descs.host || (!push && !set->layout) ||
          (set->layout && (set->layout->flags &
           VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT))) {
         hazard = true;
         break;
      }

      for (unsigned d = 0; d < set->desc_count && !hazard; d++) {
         const uint32_t *w = (const uint32_t *)((const uint8_t *)set->descs.host +
                                                d * PANVK_DESCRIPTOR_SIZE);
         if ((w[0] & 0xf) != MALI_DESCRIPTOR_TYPE_TEXTURE)
            continue;

         uint64_t surfaces = w[4] | ((uint64_t)w[5] << 32);
         const struct panvk_view_map_entry *e =
            _mesa_hash_table_u64_search(dev->view_map.ht, surfaces);
         if (!e) {
            hazard = true;
            break;
         }
         for (unsigned i = 0; i < n; i++) {
            if (e->image == atts[i].image ||
                (e->img_lo < atts[i].hi && atts[i].lo < e->img_hi))
               hazard = true;
         }
      }
   }
   simple_mtx_unlock(&dev->view_map.lock);

   return hazard;
}

static void
jm_merge_add_fs_range(struct panvk_cmd_buffer_jm_merge_state *m, uint64_t lo,
                      uint64_t hi)
{
   /* Hulls: ranges closer than this merge, so a ring buffer read at a new
    * offset by every draw stays one entry. */
   const uint64_t gap = 1ull << 20;

   if (m->fs_unknown || lo >= hi)
      return;

   for (unsigned i = 0; i < m->fs_range_count; i++) {
      if (lo <= m->fs_ranges[i].hi + gap && m->fs_ranges[i].lo <= hi + gap) {
         m->fs_ranges[i].lo = MIN2(m->fs_ranges[i].lo, lo);
         m->fs_ranges[i].hi = MAX2(m->fs_ranges[i].hi, hi);
         return;
      }
   }

   if (m->fs_range_count == ARRAY_SIZE(m->fs_ranges)) {
      m->fs_unknown = true;
      return;
   }

   m->fs_ranges[m->fs_range_count].lo = lo;
   m->fs_ranges[m->fs_range_count].hi = hi;
   m->fs_range_count++;
}

/* Records what the fragment shader of this draw may read: buffer and
 * texture descriptors (memory object of the image) of the bound sets and
 * their dynamic buffers. Anything else makes it unknown. */
static void
jm_merge_track_fs_reads(struct panvk_cmd_buffer *cmdbuf)
{
   struct panvk_cmd_buffer_jm_merge_state *m = &cmdbuf->state.jm_merge;
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   const struct panvk_descriptor_state *desc_state =
      &cmdbuf->state.gfx.desc_state;
   const struct panvk_shader_variant *fs =
      cmdbuf->state.gfx.fs.shader
         ? panvk_shader_only_variant(cmdbuf->state.gfx.fs.shader)
         : NULL;

   if (m->fs_unknown || !fs)
      return;

   if (fs->info.reads_untracked_mem || fs->info.writes_global ||
       desc_state->active_model != PANVK_DESCRIPTOR_MODEL_SETS) {
      m->fs_unknown = true;
      return;
   }

   simple_mtx_lock(&dev->view_map.lock);
   for (unsigned s = 0; s < MAX_SETS && !m->fs_unknown; s++) {
      const struct panvk_descriptor_set *set = desc_state->sets[s];
      if (!set)
         continue;

      /* Push sets have no layout once written, and are never updated
       * after bind. */
      bool push = set == desc_state->push_sets[s];
      if (!set->descs.host || (!push && !set->layout) ||
          (set->layout && (set->layout->flags &
           VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT))) {
         m->fs_unknown = true;
         break;
      }

      for (unsigned d = 0; d < MAX_DYNAMIC_BUFFERS; d++) {
         if (set->dyn_bufs[d].size) {
            uint64_t lo = set->dyn_bufs[d].dev_addr +
                          desc_state->dyn_buf_offsets[s][d];
            jm_merge_add_fs_range(m, lo, lo + set->dyn_bufs[d].size);
         }
      }

      for (unsigned d = 0; d < set->desc_count && !m->fs_unknown; d++) {
         const uint32_t *w = (const uint32_t *)((const uint8_t *)set->descs.host +
                                                d * PANVK_DESCRIPTOR_SIZE);
         switch (w[0] & 0xf) {
         case MALI_DESCRIPTOR_TYPE_BUFFER: {
            uint64_t lo = w[2] | ((uint64_t)w[3] << 32);
            jm_merge_add_fs_range(m, lo, lo + w[1]);
            break;
         }
         case MALI_DESCRIPTOR_TYPE_TEXTURE: {
            uint64_t surfaces = w[4] | ((uint64_t)w[5] << 32);
            const struct panvk_view_map_entry *e =
               dev->view_map.ht
                  ? _mesa_hash_table_u64_search(dev->view_map.ht, surfaces)
                  : NULL;
            if (!e)
               m->fs_unknown = true;
            else
               jm_merge_add_fs_range(m, e->mem_lo, e->mem_hi);
            break;
         }
         case MALI_DESCRIPTOR_TYPE_NULL:
         case MALI_DESCRIPTOR_TYPE_SAMPLER:
            break;
         default:
            m->fs_unknown = true;
            break;
         }
      }
   }
   simple_mtx_unlock(&dev->view_map.lock);
}

/* Records in the current batch what the draw writes (attachments) and what
 * its fragment shader may read (copy merge). Called by
 * jm_merge_before_draw() and again by prepare_draw() after its own batch
 * splits (job-index limit, heap budget) and so for every draw that lands in
 * a batch: each multi-draw-indirect command, each view of a multiview GS
 * draw, and the draw after an end-of-draw split in jm_draw_indirect().
 * Without that, open_batch() cleared the state and the rest of the draws
 * went unrecorded in the new batch, which a later pass could merge into. */
static void
jm_merge_record_draw(struct panvk_cmd_buffer *cmdbuf)
{
   struct panvk_cmd_buffer_jm_merge_state *m = &cmdbuf->state.jm_merge;

   if (!cmdbuf->cur_batch)
      return;

   if (!PANVK_DEBUG(NO_COPY_MERGE))
      jm_merge_track_fs_reads(cmdbuf);

   if (cmdbuf->vk.dynamic_graphics_state.rs.rasterizer_discard_enable)
      return;

   uint32_t w = 0;
   for (uint32_t i = 0; i < MAX_RTS; i++) {
      if (cmdbuf->state.gfx.render.bound_attachments &
          MESA_VK_RP_ATTACHMENT_COLOR_BIT(i))
         w |= BITFIELD_BIT(i);
   }
   if (writes_depth(cmdbuf))
      w |= JM_MERGE_Z_BIT;
   if (writes_stencil(cmdbuf))
      w |= JM_MERGE_S_BIT;

   m->written_cur |= w;
}

/* A pass that may start a merged batch: its loadOp CLEAR attachments are
 * written by the batch's fragment job like the draws' outputs, so a later
 * pass of the batch that samples one must split the batch too (pass 1 only
 * clears and stores the depth, pass 2 loads it in GENERAL layout and samples
 * it). Merged passes always LOAD, so only the first pass of a batch clears.
 * Writing the same attachment again needs no split: only reads count in
 * jm_merge_draw_hazard(). */
static void
jm_merge_record_clears(struct panvk_cmd_buffer *cmdbuf,
                       const VkRenderingInfo *info)
{
   struct panvk_cmd_buffer_jm_merge_state *m = &cmdbuf->state.jm_merge;
   uint32_t w = 0;

   for (uint32_t i = 0; i < info->colorAttachmentCount; i++) {
      const VkRenderingAttachmentInfo *att = &info->pColorAttachments[i];
      if (att->imageView != VK_NULL_HANDLE &&
          att->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR)
         w |= BITFIELD_BIT(i);
   }
   if (info->pDepthAttachment &&
       info->pDepthAttachment->imageView != VK_NULL_HANDLE &&
       info->pDepthAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR)
      w |= JM_MERGE_Z_BIT;
   if (info->pStencilAttachment &&
       info->pStencilAttachment->imageView != VK_NULL_HANDLE &&
       info->pStencilAttachment->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR)
      w |= JM_MERGE_S_BIT;

   m->written_cur |= w;
}

/* prepare_draw(), first application draw of a merged pass: v9 keeps the
 * provoking vertex mode in the batch's tiler context and FBD, and a merged
 * pass skipped cmd_init_render_state(), so the mode is still the one an
 * earlier pass of the batch committed to. Render pass instances may use
 * different modes (pass 1 FIRST, pass 2 LAST): close the batch with the old
 * mode and continue the pass in a new one. vk_meta draws take any mode;
 * a mode chosen only provisionally (meta draws so far) is re-emitted by
 * set_provoking_vertex_mode() instead. */
static void
jm_merge_pv_split(struct panvk_cmd_buffer *cmdbuf)
{
   struct panvk_cmd_buffer_jm_merge_state *m = &cmdbuf->state.jm_merge;
   struct panvk_rendering_state *render = &cmdbuf->state.gfx.render;

   if (!m->pv_carried || cmdbuf->state.gfx.vk_meta || !cmdbuf->cur_batch)
      return;

   m->pv_carried = false;

   enum u_tristate want = u_tristate_make(
      cmdbuf->vk.dynamic_graphics_state.rs.provoking_vertex ==
      VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT);
   if (render->provoking_vertex_provisional ||
       render->first_provoking_vertex == U_TRISTATE_UNSET ||
       render->first_provoking_vertex == want)
      return;

   panvk_per_arch(cmd_close_batch)(cmdbuf);
   panvk_per_arch(cmd_open_batch)(cmdbuf);
   /* As a hazard split: the rest of the pass runs after the closed batch's
    * fragment job. */
   cmdbuf->cur_batch->no_frag_dep = false;
   render->first_provoking_vertex = U_TRISTATE_UNSET;
   VALK_STAT_ADD(rp_merge_splits, 1);
}

/* Called before every draw: split the merged batch if the draw may read
 * what an earlier pass of it wrote, then record what the draw writes. */
static void
jm_merge_before_draw(struct panvk_cmd_buffer *cmdbuf)
{
   struct panvk_cmd_buffer_jm_merge_state *m = &cmdbuf->state.jm_merge;

   if (!cmdbuf->cur_batch)
      return;

   if (m->merged && m->written_prev &&
       jm_merge_draw_hazard(cmdbuf, m->written_prev)) {
      panvk_per_arch(cmd_close_batch)(cmdbuf);
      panvk_per_arch(cmd_open_batch)(cmdbuf);
      /* The draw reads what the closed batch's fragment job writes, maybe
       * in its vertex shader. */
      cmdbuf->cur_batch->no_frag_dep = false;
      VALK_STAT_ADD(rp_merge_splits, 1);
   }

   jm_merge_record_draw(cmdbuf);
}
#endif

#if PAN_ARCH == 9
/* LOCAL (Valkyrie, RP4-90): multiViewport. A GS (rasterization variant)
 * writing gl_ViewportIndex with more than one viewport: its rasterization
 * draw is issued once per viewport, each with that viewport's transform
 * (sysvals) and scissor, and the variant drops the primitives of the other
 * viewports (panvk_lower_gs_viewport_select()). Returns the number of
 * viewports to loop over, 0 = one plain draw. */
static uint32_t
jm_rast_viewports(struct panvk_cmd_buffer *cmdbuf)
{
   if (!cmdbuf->state.gfx.gs.shader ||
       cmdbuf->vk.dynamic_graphics_state.vp.viewport_count < 2)
      return 0;
   const struct panvk_shader_variant *rast = get_hw_vs(cmdbuf);
   if (!(rast->info.outputs_written & VARYING_BIT_VIEWPORT))
      return 0;
   return cmdbuf->vk.dynamic_graphics_state.vp.viewport_count;
}

/* Rebuild the viewport sysvals and the SCISSOR word for viewport vp; the
 * rasterization variant keeps primitives of viewport vp_plus1 - 1 (0 = all). */
static void
jm_select_viewport(struct panvk_cmd_buffer *cmdbuf,
                   const struct panvk_draw_info *info, uint32_t vp,
                   uint32_t vp_plus1)
{
   cmdbuf->state.gfx.jm_vp = vp;
   BITSET_SET(cmdbuf->vk.dynamic_graphics_state.dirty,
              MESA_VK_DYNAMIC_VP_VIEWPORTS);
   BITSET_SET(cmdbuf->vk.dynamic_graphics_state.dirty,
              MESA_VK_DYNAMIC_VP_SCISSORS);
   panvk_per_arch(cmd_prepare_draw_sysvals)(
      cmdbuf, info, panvk_shader_only_variant(get_fs(cmdbuf)));
   prepare_vp(cmdbuf);
   cmdbuf->state.gfx.sysvals.vs.vp_plus1 = vp_plus1;
   gfx_state_set_dirty(cmdbuf, VS_PUSH_UNIFORMS);
   gfx_state_set_dirty(cmdbuf, FS_PUSH_UNIFORMS);
}
#endif

#if PAN_ARCH == 9
static void jm_draw_tess(struct panvk_cmd_buffer *cmdbuf,
                         struct panvk_draw_data *draw);
#endif

static void
panvk_cmd_draw(struct panvk_cmd_buffer *cmdbuf, struct panvk_draw_data *draw)
{
#if PAN_ARCH == 9
   /* LOCAL (Valkyrie, RP4-71): before anything looks at the GS. */
   if (jm_xfb_bind_gs(cmdbuf, draw->info.prim) != VK_SUCCESS)
      return;
#endif
   const struct panvk_shader_variant *vs =
      get_hw_vs(cmdbuf);
   VkResult result;

   /* If there's no vertex shader, we can skip the draw. */
#if PAN_ARCH == 9
   /* LOCAL (Valkyrie, RP4-93): tessellation draws (direct; indirect ones
    * come through panvk_cmd_draw_indirect()). */
   if (cmdbuf->state.gfx.tes.shader) {
      jm_merge_before_draw(cmdbuf);
      if (!draw->jm_views)
         jm_draw_stats_direct(cmdbuf, draw);
      jm_draw_tess(cmdbuf, draw);
      return;
   }

   const struct panvk_shader *gs = cmdbuf->state.gfx.gs.shader;
   bool is_points = gs ? gs->gs_info.mode == MESA_PRIM_POINTS
                       : draw->info.prim == MESA_PRIM_POINTS;
   if (!panvk_priv_mem_check_alloc(is_points ? vs->spds.pos_points
                                             : vs->spds.pos_triangles)) {
      /* LOCAL (Valkyrie, RP4-71): the primitives still count. */
      if (cmdbuf->state.gfx.xfb.pgq[0] && !gs) {
         jm_merge_before_draw(cmdbuf);
         jm_pgq_draw(cmdbuf, &draw->info);
      }
      return;
   }

   jm_merge_before_draw(cmdbuf);

   /* LOCAL (Valkyrie, RP4-71): once per API draw (not per GS view). */
   if (!draw->jm_views)
      jm_draw_stats_direct(cmdbuf, draw);

   if (gs && cmdbuf->state.gfx.render.view_mask && !draw->jm_views) {
      jm_gs_per_view(cmdbuf, draw, panvk_cmd_draw);
      return;
   }

   if (gs && draw->info.index.index_size && draw->info.index.restart_enable) {
      jm_draw_gs_indirect(cmdbuf, draw);
      return;
   }

   /* LOCAL (Valkyrie, RP4-72) */
   if (gs && !jm_gs_direct_fits(cmdbuf, &draw->info))
      return;
#else
   if (!panvk_priv_mem_check_alloc(vs->rsd))
      return;
#endif

   cmdbuf->state.gfx.fs.required =
      fs_required(&cmdbuf->state.gfx, &cmdbuf->vk.dynamic_graphics_state);

#if PAN_ARCH == 9
   if (cmdbuf->state.gfx.vi.base_instance != draw->info.instance.base) {
      cmdbuf->state.gfx.vi.base_instance = draw->info.instance.base;
      gfx_state_set_dirty(cmdbuf, BASE_INSTANCE);
   }

   /* The index range job writes this draw's push uniforms: give it its own
    * copy (see panvk_draw_add_index_range_job()). With a GS, this is done
    * for the rasterization draw, after jm_launch_gs(). */
   bool index_range = false;
   uint64_t index_range_cmd = 0;
   if (!gs) {
      index_range = jm_index_range_cmd(cmdbuf, vs, draw, &index_range_cmd);
      if (index_range && !index_range_cmd)
         return;
   }
#endif

#if PAN_ARCH == 9
   if (gs) {
      result = jm_prepare_poly(cmdbuf, &draw->info);
      if (result != VK_SUCCESS)
         return;

      /* LOCAL (Valkyrie, RP4-72): charged by prepare_draw(). */
      draw->jm_rast_vertices = jm_draw_heap_vertices(
         cmdbuf, draw->info.prim, draw->info.vertex.count,
         draw->info.instance.count);
   }
#endif

   result = prepare_draw(cmdbuf, draw);
   if (result != VK_SUCCESS)
      return;

#if PAN_ARCH != 9
   pan_pack_work_groups_compute(&draw->invocation, 1, draw->vertex_range,
                                draw->info.instance.count, 1, 1, 1, true,
                                false);
#endif

   struct panvk_batch *batch = cmdbuf->cur_batch;

#if PAN_ARCH == 9
   /* LOCAL (Valkyrie, RP4-71) */
   jm_pgq_draw(cmdbuf, &draw->info);

   unsigned gs_job = 0;
   if (gs) {
      /* GS with a dynamic index buffer allocate from the poly heap. */
      if (gs->gs_info.shape == POLY_GS_SHAPE_DYNAMIC_INDEXED) {
         result = panvk_per_arch(cmd_init_poly_heap)(cmdbuf, &gs_job);
         if (result != VK_SUCCESS) {
            vk_command_buffer_set_error(&cmdbuf->vk, result);
            return;
         }
      }

      if (!jm_launch_gs(cmdbuf, draw, &gs_job)) {
         clear_dirty_after_draw(cmdbuf);
         return;
      }

      index_range = jm_index_range_cmd(cmdbuf, vs, draw, &index_range_cmd);
      if (index_range && !index_range_cmd)
         return;
   }
#endif

   unsigned copy_desc_job_id =
      draw->jobs.vertex_copy_desc.gpu
         ? pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_COMPUTE, false, false,
                          0, 0, &draw->jobs.vertex_copy_desc, false)
         : 0;

   if (draw->jobs.frag_copy_desc.gpu) {
      /* We don't need to add frag_copy_desc as a dependency because the
       * tiler job doesn't execute the fragment shader, the fragment job
       * will, and the tiler/fragment synchronization happens at the batch
       * level. */
      pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_COMPUTE, false, false, 0, 0,
                     &draw->jobs.frag_copy_desc, false);
   }

   uint32_t view_mask = draw_view_mask(cmdbuf, draw);
   assert(view_mask == 0 || util_bitcount(view_mask) <= batch->fb.layer_count);
   uint32_t enabled_layer_count = view_mask
                                     ? util_bitcount(view_mask)
                                     : cmdbuf->state.gfx.render.layer_count;

#if PAN_ARCH == 9
   /* LOCAL (Valkyrie, RP4-90): multiViewport, once per viewport. */
   const uint32_t rast_vps = jm_rast_viewports(cmdbuf);
#else
   const uint32_t rast_vps = 0;
#endif
   for (uint32_t i = 0; i < enabled_layer_count; i++) {
      const uint32_t layer = (view_mask != 0) ? u_bit_scan(&view_mask) : i;
    for (uint32_t vpi = 0; vpi < MAX2(rast_vps, 1); vpi++) {
#if PAN_ARCH == 9
      if (rast_vps)
         jm_select_viewport(cmdbuf, &draw->info, vpi, vpi + 1);
#endif
      result = prepare_draw_layer(cmdbuf, draw, layer);
      if (result != VK_SUCCESS)
         return;

      if (vs->info.vs.idvs) {
#if PAN_ARCH == 9
         unsigned range_job = gs_job;
         if (index_range) {
            range_job = panvk_draw_add_index_range_job(
               cmdbuf, vs, draw, index_range_cmd,
               draw->info.index.buffer_dev_addr + draw->info.index.offset,
               draw->info.vertex.count, gs_job);
         }
         pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_MALLOC_VERTEX, false,
                        false, range_job, copy_desc_job_id, &draw->jobs.idvs,
                        false);
#else
         pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_INDEXED_VERTEX, false,
                        false, 0, copy_desc_job_id, &draw->jobs.idvs, false);
#endif
      } else {
#if PAN_ARCH != 9
         unsigned vjob_id =
            pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_VERTEX, false, false,
                           0, copy_desc_job_id, &draw->jobs.vertex, false);

         if (draw->jobs.tiler.gpu != 0) {
            pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_TILER, false, false,
                           vjob_id, 0, &draw->jobs.tiler, false);
         }
#endif
      }
    }
   }

#if PAN_ARCH == 9
   if (rast_vps)
      jm_select_viewport(cmdbuf, &draw->info, 0, 0);
#endif

   clear_dirty_after_draw(cmdbuf);
}

#if PAN_ARCH == 9
/* LOCAL (Valkyrie, RP4-90): indices an out-of-range indexed draw is copied
 * into under robustBufferAccess2 (PANVK_DEBUG=dxvk), see
 * panlib_draw_indexed_indirect_helper(). */
#define PANVK_ROBUST_INDEX_CAP 4096
#endif

#if PAN_ARCH == 9
/* Indirect draw of the hardware VS. first_dep is a job of the current batch
 * the draw must wait on (the GS jobs of jm_draw_gs_indirect()), or 0. */
static void
jm_draw_indirect(struct panvk_cmd_buffer *cmdbuf,
                 struct panvk_draw_data *draw, unsigned first_dep)
{
   const struct panvk_shader_variant *vs =
      get_hw_vs(cmdbuf);
   VkResult result;

   /* If there's no vertex shader, we can skip the draw. */
   if (!panvk_priv_mem_check_alloc(vs->spds.pos_points) &&
       !panvk_priv_mem_check_alloc(vs->spds.pos_triangles))
      return;

   /* Needs to be done before get_fs() is called because it depends on
    * fs.required being initialized.
    */
   cmdbuf->state.gfx.fs.required =
      fs_required(&cmdbuf->state.gfx, &cmdbuf->vk.dynamic_graphics_state);

   /* firstInstance is only known on the GPU: emit the attribute descriptors
    * with base instance 0 in a fresh driver set and let the draw helper add
    * firstInstance * stride to the ones that change with it.
    */
   cmdbuf->state.gfx.vi.base_instance = 0;
   gfx_state_set_dirty(cmdbuf, BASE_INSTANCE);

   struct panvk_batch *first_dep_batch = cmdbuf->cur_batch;
   result = prepare_draw(cmdbuf, draw);
   if (result != VK_SUCCESS)
      return;

   /* A new batch runs after the one holding first_dep, as long as it is
    * not vtc_indep (panvk_queue_submit_batch()). */
   if (cmdbuf->cur_batch != first_dep_batch) {
      if (first_dep)
         cmdbuf->cur_batch->no_frag_dep = false;
      first_dep = 0;
   }
   draw->jm_batch = cmdbuf->cur_batch;

   const uint32_t attribs_mask =
      cmdbuf->state.gfx.tes.shader /* RP4-93: the TES has no attributes */
         ? 0
         : cmdbuf->state.gfx.vi.attribs_changing_on_base_instance;
   uint64_t attribs_dev_addr = 0, attrib_infos_dev_addr = 0;
   if (attribs_mask) {
      const struct vk_dynamic_graphics_state *dyns =
         &cmdbuf->vk.dynamic_graphics_state;
      struct pan_ptr infos = panvk_cmd_alloc_dev_mem(
         cmdbuf, desc,
         MAX_VS_ATTRIBS * sizeof(struct libpan_draw_helper_attrib_info), 8);
      if (!infos.gpu)
         return;

      struct libpan_draw_helper_attrib_info *info = infos.cpu;
      u_foreach_bit(i, attribs_mask) {
         const struct vk_vertex_attribute_state *attrib =
            &dyns->vi->attributes[i];
         info[i] = (struct libpan_draw_helper_attrib_info){
            .base_offset = attrib->offset,
            .stride = dyns->vi_binding_strides[attrib->binding],
         };
      }

      /* The attribute descriptors are the first MAX_VS_ATTRIBS entries of
       * the VS driver set (prepare_vs_driver_set()).
       */
      attribs_dev_addr = cmdbuf->state.gfx.vs.desc.driver_set.dev_addr;
      attrib_infos_dev_addr = infos.gpu;
   }

   struct panvk_batch *batch = cmdbuf->cur_batch;
   struct panvk_precomp_ctx precomp_ctx = panvk_per_arch(precomp_cs)(cmdbuf);

   uint32_t view_mask = draw_view_mask(cmdbuf, draw);
   assert(view_mask == 0 || util_bitcount(view_mask) <= batch->fb.layer_count);
   uint32_t enabled_layer_count = view_mask
                                     ? util_bitcount(view_mask)
                                     : cmdbuf->state.gfx.render.layer_count;

   for (uint32_t i = 0; i < enabled_layer_count; i++) {
      const uint32_t layer = (view_mask != 0) ? u_bit_scan(&view_mask) : i;

      gfx_state_set_dirty(cmdbuf, VS_PUSH_UNIFORMS);

      result = prepare_draw_layer(cmdbuf, draw, layer);
      if (result != VK_SUCCESS)
         return;

      uint64_t first_vertex_sysval = 0x8ull << 60;
      uint64_t first_instance_sysval = 0x8ull << 60;
      if (shader_uses_sysval(vs, graphics, vs.first_vertex)) {
         first_vertex_sysval =
            cmdbuf->state.gfx.hw_vs.push_uniforms +
            shader_remapped_sysval_offset(
               vs, sysval_offset(graphics, vs.first_vertex));
      }

      if (shader_uses_sysval(vs, graphics, vs.base_instance)) {
         first_instance_sysval =
            cmdbuf->state.gfx.hw_vs.push_uniforms +
            shader_remapped_sysval_offset(
               vs, sysval_offset(graphics, vs.base_instance));
      }

      enum panlib_barrier indirect_barrier =
         PANLIB_BARRIER_JM_SUPPRESS_PREFETCH;

      /* LOCAL (Valkyrie): vertex guard range, see
       * panvk_draw_add_index_range_job(). */
      unsigned range_job = panvk_draw_add_index_range_job(
         cmdbuf, vs, draw, draw->info.indirect.buffer_dev_addr,
         draw->info.index.buffer_dev_addr,
         draw->info.index.index_size
            ? draw->info.index.buffer_size / draw->info.index.index_size
            : 0,
         first_dep);
      uint64_t range_min_sysval = 0x8ull << 60;
      uint64_t range_max_sysval = 0x8ull << 60;
      if (shader_uses_sysval(vs, graphics, vs.vertex_range_min)) {
         range_min_sysval = hw_vs_sysval_addr(
            cmdbuf, vs, sysval_offset(graphics, vs.vertex_range_min));
         range_max_sysval = hw_vs_sysval_addr(
            cmdbuf, vs, sysval_offset(graphics, vs.vertex_range_max));
      }

      struct panlib_precomp_grid indirect_grid =
         panlib_1d_with_jm_deps(1, range_job, 0);

      if (draw->info.index.index_size) {
         /* LOCAL (Valkyrie, RP4-90): robustBufferAccess2 index fetch, see
          * panlib_draw_indexed_indirect_helper(). */
         uint64_t robust_indices = 0;
         if (PANVK_DEBUG(DXVK) &&
             cmdbuf->vk.base.device->enabled_features.robustBufferAccess2) {
            struct pan_ptr mem = panvk_cmd_alloc_dev_mem(
               cmdbuf, desc,
               PANVK_ROBUST_INDEX_CAP * draw->info.index.index_size, 4);
            robust_indices = mem.gpu;
         }
         const struct panlib_draw_indexed_indirect_helper_args args = {
            .cmd = draw->info.indirect.buffer_dev_addr,
            .idvs_job = draw->jobs.idvs.gpu,
            .index_buffer_ptr = draw->info.index.buffer_dev_addr,
            .first_vertex_sysval = first_vertex_sysval,
            .first_instance_sysval = first_instance_sysval,
            .index_size = draw->info.index.index_size,
            .attribs = attribs_dev_addr,
            .attrib_infos = attrib_infos_dev_addr,
            .attribs_mask = attribs_mask,
            .robust_indices = robust_indices,
            .index_count_max =
               draw->info.index.buffer_size / draw->info.index.index_size,
            .robust_index_cap = PANVK_ROBUST_INDEX_CAP,
         };
         panlib_draw_indexed_indirect_helper_struct(&precomp_ctx, indirect_grid,
                                                    indirect_barrier, args);
      } else {
         const struct panlib_draw_indirect_helper_args args = {
            .cmd = draw->info.indirect.buffer_dev_addr,
            .idvs_job = draw->jobs.idvs.gpu,
            .first_vertex_sysval = first_vertex_sysval,
            .first_instance_sysval = first_instance_sysval,
            .attribs = attribs_dev_addr,
            .attrib_infos = attrib_infos_dev_addr,
            .vertex_range_min_sysval = range_min_sysval,
            .vertex_range_max_sysval = range_max_sysval,
            .attribs_mask = attribs_mask,
         };
         panlib_draw_indirect_helper_struct(&precomp_ctx, indirect_grid,
                                            indirect_barrier, args);
      }

      uint32_t helper_job = batch->vtc_jc.job_index;

      /* LOCAL (Valkyrie): depend on the helper through dependency 1;
       * pan_jc_add_job() replaces dependency 2 of tiling jobs with the
       * previous tiling job, which would drop the wait on the helper that
       * patches this job and writes its sysvals. */
      pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_MALLOC_VERTEX, false,
                     false, helper_job, helper_job, &draw->jobs.idvs, false);
   }

   /*
    * We split every ~1024 indirect draw.  This avoids timeouts on batches
    * with thousands of draws (see
    * "dEQP-VK.api.command_buffers.many_indirect_draws_on_secondary"), while
    * not splitting so much that the TLS budget goes crazy.
    */
   if (batch->vtc_jc.job_index > (5 * 1024)) {
      panvk_per_arch(cmd_close_batch)(cmdbuf);
      batch = panvk_per_arch(cmd_open_batch)(cmdbuf);
   }

   clear_dirty_after_draw(cmdbuf);

   /* The driver set now holds this draw's firstInstance (written by the
    * helper): make the next draw emit its own.
    */
   cmdbuf->state.gfx.vi.base_instance = UINT32_MAX;
}

/* GS draw through the libpoly indirect path: indirect draws, and direct
 * draws with primitive restart (unrolled by panlib_unroll_restart, which
 * makes them indirect). The jobs, chained through dependency 1:
 *
 *   [poly heap reset] -> [unroll_restart] -> panlib_jm_gs_setup_indirect ->
 *   SW VS (grid patched) -> GS main (grid patched) -> rasterization draw
 *   (jm_draw_indirect() on gp->draw).
 */
/* LOCAL (Valkyrie, RP4-72): poly heap bytes a GS draw through
 * jm_draw_gs_indirect() allocates on the GPU, for the per-batch budget
 * (jm_poly_budget()). Direct draws with primitive restart: an upper bound
 * (restarts only shrink the unrolled draw), as the GPU code sizes them:
 * unrolled index buffer (panlib_unroll_restart), SW VS outputs of every
 * unrolled index, GS count buffer and GS index buffer
 * (poly_gs_setup_indirect_inner()). Indirect draws: unknown on the CPU, so a
 * fixed charge, which caps the number of indirect GS draws per batch. */
#define JM_GS_INDIRECT_POLY_EST (1024 * 1024)

static uint64_t
jm_gs_poly_est(const struct panvk_cmd_buffer *cmdbuf,
               const struct panvk_draw_info *api)
{
   if (api->indirect.buffer_dev_addr)
      return JM_GS_INDIRECT_POLY_EST;

   const struct panvk_shader *gs = cmdbuf->state.gfx.gs.shader;
   const struct poly_gs_info *gsi = &gs->gs_info;
   const struct panvk_shader_variant *vs =
      jm_pre_gs_variant(cmdbuf);
   const struct poly_geometry_params *gp = &cmdbuf->state.gfx.poly.gp;
   const enum mesa_prim dprim = u_decomposed_prim(api->prim);
   const uint64_t prims =
      u_decomposed_prims_for_vertices(api->prim, api->vertex.count);
   const uint64_t verts = prims * mesa_vertices_per_prim(dprim);
   const uint64_t inst = api->instance.count;
   uint64_t est = verts * api->index.index_size + 16;

   est += verts * inst * util_bitcount64(vs->info.outputs_written) * 16 + 16;
   if (gsi->prefix_sum)
      est += prims * inst * gp->count_buffer_stride + 16;
   if (gsi->shape == POLY_GS_SHAPE_DYNAMIC_INDEXED)
      est += (uint64_t)gsi->max_indices * prims * inst * 4 + 16;

   return est;
}

static void
jm_draw_gs_indirect(struct panvk_cmd_buffer *cmdbuf,
                    struct panvk_draw_data *draw)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   const struct panvk_shader *gs = cmdbuf->state.gfx.gs.shader;
   const struct poly_gs_info *gsi = &gs->gs_info;
   const struct panvk_shader_variant *vs =
      jm_pre_gs_variant(cmdbuf);
   const struct panvk_shader_variant *main = panvk_main_gs_variant(gs);
   const struct panvk_shader_variant *rast = get_hw_vs(cmdbuf);
   VkResult result;

   if (!panvk_priv_mem_check_alloc(gsi->mode == MESA_PRIM_POINTS
                                      ? rast->spds.pos_points
                                      : rast->spds.pos_triangles))
      return;

   if (cmdbuf->state.gfx.render.view_mask && !draw->jm_views) {
      jm_gs_per_view(cmdbuf, draw, jm_draw_gs_indirect);
      return;
   }

   /* panvk_cmd_draw_indirect() splits multi-draws and applies the indirect
    * count (jm_predicate_indirect()). */
   assert(draw->info.indirect.draw_count <= 1 &&
          !draw->info.indirect.count_buffer_dev_addr);

   cmdbuf->state.gfx.fs.required =
      fs_required(&cmdbuf->state.gfx, &cmdbuf->vk.dynamic_graphics_state);

   /* firstInstance is applied on the GPU (see jm_draw_indirect()). */
   cmdbuf->state.gfx.vi.base_instance = 0;
   gfx_state_set_dirty(cmdbuf, BASE_INSTANCE);

   const uint64_t heap_state = panvk_priv_mem_dev_addr(dev->poly_heap.state);
   const uint64_t heap_base = dev->poly_heap.buffer->addr.dev;
   const uint64_t heap_size = dev->poly_heap.buffer->bo->size;

   /* Primitive restart: the unrolled draw is an indexed indirect draw of the
    * decomposed primitive, from an index buffer in the poly heap. */
   const struct panvk_draw_info in_info = draw->info;
   uint64_t unrolled_draw = 0;
   if (in_info.index.index_size && in_info.index.restart_enable) {
      uint64_t in_draw = in_info.indirect.buffer_dev_addr;
      if (!in_draw) {
         const VkDrawIndexedIndirectCommand cmd = {
            .indexCount = in_info.vertex.count,
            .instanceCount = in_info.instance.count,
            .firstIndex = in_info.index.offset / in_info.index.index_size,
            .vertexOffset = in_info.vertex.base,
            .firstInstance = in_info.instance.base,
         };
         in_draw = panvk_cmd_upload_dev_mem(cmdbuf, desc, &cmd, sizeof(cmd),
                                            4).gpu;
         if (!in_draw)
            return;
      }

      struct pan_ptr out = panvk_cmd_alloc_dev_mem(
         cmdbuf, desc, sizeof(VkDrawIndexedIndirectCommand), 4);
      if (!out.gpu)
         return;

      draw->info = (struct panvk_draw_info){
         .index.index_size = in_info.index.index_size,
         .index.buffer_dev_addr = heap_base,
         .index.buffer_size = heap_size,
         .indirect.buffer_dev_addr = out.gpu,
         .indirect.draw_count = 1,
         .prim = u_decomposed_prim(in_info.prim),
      };
      unrolled_draw = in_draw;
   } else if (!in_info.indirect.buffer_dev_addr) {
      UNREACHABLE("direct GS draws without restart go through jm_launch_gs");
   }

   result = jm_prepare_poly(cmdbuf, &draw->info);
   if (result != VK_SUCCESS)
      return;

   /* LOCAL (Valkyrie, RP4-72) */
   draw->jm_poly_est = jm_gs_poly_est(cmdbuf, &in_info);
   draw->jm_rast_vertices =
      in_info.indirect.buffer_dev_addr
         ? jm_gs_indirect_rast_vertices(cmdbuf)
         : jm_draw_heap_vertices(cmdbuf, in_info.prim, in_info.vertex.count,
                                 in_info.instance.count);

   result = prepare_draw(cmdbuf, draw);
   if (result != VK_SUCCESS)
      return;

   struct panvk_batch *batch = cmdbuf->cur_batch;
   unsigned dep = 0;

   /* LOCAL (Valkyrie, RP4-93): the tessellator output this draw reads sits
    * in the poly heap of an earlier batch: continue its allocations. */
   if (draw->jm_poly_batch && draw->jm_poly_batch != batch &&
       !batch->jm_poly_heap_ready) {
      batch->jm_poly_heap_ready = true;
      batch->jm_poly_heap_job = 0;
      batch->jm_poly_est = draw->jm_poly_batch->jm_poly_est;
   }

   result = panvk_per_arch(cmd_init_poly_heap)(cmdbuf, &dep);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmdbuf->vk, result);
      return;
   }

   struct panvk_precomp_ctx precomp_ctx = panvk_per_arch(precomp_cs)(cmdbuf);

   if (unrolled_draw) {
      const struct vk_dynamic_graphics_state *dyns =
         &cmdbuf->vk.dynamic_graphics_state;
      struct panlib_unroll_restart_args unroll = {
         .out_draw = draw->info.indirect.buffer_dev_addr,
         .heap = heap_state,
         .in_draw = unrolled_draw,
         .index_buffer = in_info.index.buffer_dev_addr,
         .index_buffer_range_el =
            in_info.index.buffer_size / in_info.index.index_size,
         .index_size_log2 = util_logbase2(in_info.index.index_size),
         .restart_index = u_uintN_max(in_info.index.index_size * 8),
         .flatshade_first = dyns->rs.provoking_vertex ==
                            VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT,
      };
      panlib_unroll_restart_struct(&precomp_ctx,
                                   panlib_1d_with_jm_deps(1, dep, 0),
                                   PANLIB_BARRIER_NONE, unroll,
                                   poly_compact_prim(in_info.prim));
      dep = batch->vtc_jc.job_index;
   }

   /* Compute jobs first (grid patched by the setup job), added after it. */
   static const uint32_t no_grid[3] = {1, 1, 1};
   uint64_t vs_push = 0;
   struct pan_ptr vs_job = {0}, gs_job = {0};

   if (vs->bin_size) {
      vs_job = jm_emit_gfx_cs(cmdbuf, vs, jm_pre_gs_desc(cmdbuf),
                              no_grid, &vs_push);
      if (!vs_job.gpu)
         return;
   }

   if (main->bin_size) {
      gs_job = jm_emit_gfx_cs(cmdbuf, main, &cmdbuf->state.gfx.gs.desc,
                              no_grid, NULL);
      if (!gs_job.gpu)
         return;
   }

   /* LOCAL (Valkyrie, RP4-71): XFB / query programs. */
   const bool needs_pre = jm_gs_needs_pre(cmdbuf, gs);
   struct pan_ptr count_job = {0};
   if (needs_pre && gsi->count_words &&
       panvk_count_gs_variant(gs)->bin_size) {
      count_job = jm_emit_gfx_cs(cmdbuf, panvk_count_gs_variant(gs),
                                 &cmdbuf->state.gfx.gs.desc, no_grid, NULL);
      if (!count_job.gpu)
         return;
   }

   uint64_t first_vertex_sysval = 0x8ull << 60;
   uint64_t first_instance_sysval = 0x8ull << 60;
   if (vs_job.gpu && shader_uses_sysval(vs, graphics, vs.first_vertex)) {
      first_vertex_sysval =
         vs_push + shader_remapped_sysval_offset(
                      vs, sysval_offset(graphics, vs.first_vertex));
   }
   if (vs_job.gpu && shader_uses_sysval(vs, graphics, vs.base_instance)) {
      first_instance_sysval =
         vs_push + shader_remapped_sysval_offset(
                      vs, sysval_offset(graphics, vs.base_instance));
   }

   const uint32_t attribs_mask =
      cmdbuf->state.gfx.tes.shader /* RP4-93: the TES has no attributes */
         ? 0
         : cmdbuf->state.gfx.vi.attribs_changing_on_base_instance;
   uint64_t attribs_dev_addr = 0, attrib_infos_dev_addr = 0;
   if (attribs_mask) {
      const struct vk_dynamic_graphics_state *dyns =
         &cmdbuf->vk.dynamic_graphics_state;
      struct pan_ptr infos = panvk_cmd_alloc_dev_mem(
         cmdbuf, desc,
         MAX_VS_ATTRIBS * sizeof(struct libpan_draw_helper_attrib_info), 8);
      if (!infos.gpu)
         return;

      struct libpan_draw_helper_attrib_info *info = infos.cpu;
      u_foreach_bit(i, attribs_mask) {
         const struct vk_vertex_attribute_state *attrib =
            &dyns->vi->attributes[i];
         info[i] = (struct libpan_draw_helper_attrib_info){
            .base_offset = attrib->offset,
            .stride = dyns->vi_binding_strides[attrib->binding],
         };
      }

      attribs_dev_addr = cmdbuf->state.gfx.vs.desc.driver_set.dev_addr;
      attrib_infos_dev_addr = infos.gpu;
   }

   const struct panlib_jm_gs_setup_indirect_args setup = {
      .vp = cmdbuf->state.gfx.poly.vp_addr,
      .gp = cmdbuf->state.gfx.poly.gp_addr,
      .heap = heap_state,
      .draw = draw->info.indirect.buffer_dev_addr,
      .index_buffer = draw->info.index.buffer_dev_addr,
      .vs_outputs = vs->info.outputs_written,
      .vs_job = vs_job.gpu,
      .gs_job = gs_job.gpu,
      .count_job = count_job.gpu,
      .first_vertex_sysval = first_vertex_sysval,
      .first_instance_sysval = first_instance_sysval,
      .attribs = attribs_dev_addr,
      .attrib_infos = attrib_infos_dev_addr,
      .attribs_mask = attribs_mask,
      .index_size_B = draw->info.index.index_size,
      .index_buffer_range_el =
         draw->info.index.index_size
            ? draw->info.index.buffer_size / draw->info.index.index_size
            : 0,
      .prim = draw->info.prim,
      .is_prefix_summing = gsi->prefix_sum,
      .max_indices = gsi->max_indices,
      .shape = gsi->shape,
   };
   /* LOCAL (Valkyrie, RP4-71): the byte-count kernel that wrote the draw.
    * In an earlier batch (the draw split it), this batch must not be
    * vtc_indep. */
   const unsigned first_dep = draw->jm_first_dep_batch == batch
                                 ? draw->jm_first_dep : 0;
   if (draw->jm_first_dep_batch && draw->jm_first_dep_batch != batch)
      batch->no_frag_dep = false;
   panlib_jm_gs_setup_indirect_struct(&precomp_ctx,
                                      panlib_1d_with_jm_deps(1, dep, first_dep),
                                      PANLIB_BARRIER_JM_SUPPRESS_PREFETCH,
                                      setup);
   dep = batch->vtc_jc.job_index;

   if (vs_job.gpu) {
      util_dynarray_append(&batch->jobs, vs_job.cpu);
      dep = pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_NOT_STARTED, false,
                           false, dep, 0, &vs_job, false);
   }
   if (needs_pre && !jm_launch_gs_pre(cmdbuf, no_grid, &count_job, &dep))
      return;
   if (gs_job.gpu) {
      util_dynarray_append(&batch->jobs, gs_job.cpu);
      dep = pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_NOT_STARTED, false,
                           false, dep, 0, &gs_job, false);
   }

   /* The rasterization draw: gp->draw is a VkDraw[Indexed]IndirectCommand
    * (firstInstance and vertexOffset zero). */
   struct panvk_draw_data rast_draw = {
      .info = {
         .indirect.buffer_dev_addr = cmdbuf->state.gfx.poly.gp_addr +
                                     offsetof(struct poly_geometry_params,
                                              draw),
         .indirect.draw_count = 1,
         .prim = gsi->mode,
      },
      .jm_views = draw->jm_views,
   };
   if (gsi->shape == POLY_GS_SHAPE_DYNAMIC_INDEXED) {
      rast_draw.info.index.buffer_dev_addr = heap_base;
      rast_draw.info.index.buffer_size = heap_size;
   } else if (gsi->shape == POLY_GS_SHAPE_STATIC_INDEXED) {
      rast_draw.info.index.buffer_dev_addr =
         cmdbuf->state.gfx.poly.gp.output_index_buffer;
      rast_draw.info.index.buffer_size =
         gsi->max_indices * poly_gs_index_size(gsi->shape);
   }
   if (poly_gs_indexed(gsi->shape)) {
      rast_draw.info.index.index_size = poly_gs_index_size(gsi->shape);
      rast_draw.info.index.restart_enable = true;
   }

   /* LOCAL (Valkyrie, RP4-71): after the GS, a barrier job. */
   if (jm_gs_stats_active(cmdbuf)) {
      jm_gs_stats(cmdbuf, &rast_draw.info);
      dep = 0;
   }

   gfx_state_set_dirty(cmdbuf, VS_PUSH_UNIFORMS);
   /* LOCAL (Valkyrie, RP4-90): multiViewport, once per viewport. */
   const uint32_t rast_vps = jm_rast_viewports(cmdbuf);
   if (rast_vps) {
      for (uint32_t vpi = 0; vpi < rast_vps; vpi++) {
         jm_select_viewport(cmdbuf, &rast_draw.info, vpi, vpi + 1);
         jm_draw_indirect(cmdbuf, &rast_draw, dep);
      }
      jm_select_viewport(cmdbuf, &rast_draw.info, 0, 0);
   } else {
      jm_draw_indirect(cmdbuf, &rast_draw, dep);
   }

   /* LOCAL (Valkyrie, RP4-72): if prepare_draw() of the rasterization draw
    * opened a new batch (job-index limit), that draw reads what the GS jobs
    * of the previous batch allocated: the new batch must not reset the poly
    * heap under it, so it continues the previous batch's allocations. */
   struct panvk_batch *rast_batch = rast_draw.jm_batch;
   if (rast_batch && rast_batch != batch && !rast_batch->jm_poly_heap_ready) {
      rast_batch->jm_poly_heap_ready = true;
      rast_batch->jm_poly_heap_job = 0;
      rast_batch->jm_poly_est = batch->jm_poly_est;
   }
}
#endif


#if PAN_ARCH == 9
/* LOCAL (Valkyrie, RP4-93): tessellation by compute emulation on the v9 job
 * manager, after Honeykrisp (hk_launch_tess()). Per draw, in the vertex/tiler
 * chain through dependency 1:
 *
 *   [poly heap reset] -> [panlib_jm_tess_setup_indirect] -> SW VS -> TCS ->
 *   panlib_tess_<domain>(COUNT) -> panlib_jm_prefix_sum_tess ->
 *   panlib_tess_<domain>(WITH_COUNTS) -> rasterization draw
 *
 * The rasterization draw is an indexed indirect draw (p->out_draws, 32-bit
 * indices in the poly heap) of the TES hardware variant. Direct draws size
 * the per-patch buffers on the CPU, indirect ones in the setup kernel. The
 * tessellator output (indices, points) is allocated by the prefix sum, which
 * drops a draw that does not fit (or is bigger than the tiler heap share it
 * is charged, jm_tess_rast_vertices()). */

/* Poly heap bytes charged per tessellation draw (unknown on the CPU). */
#define JM_TESS_POLY_EST (2 * 1024 * 1024)

/* Most patches of one draw: patch * POLY_TES_PATCH_ID_STRIDE is a 32-bit
 * vertex ID. */
#define JM_TESS_MAX_PATCHES (1u << 19)

/* The tiler heap a batch's tessellation draws may take: half the batch's
 * budget, charged once to the first tessellation draw of a batch
 * (panvk_batch::jm_tess_reserved). What the tessellator emits is bounded on
 * the GPU through the poly heap bottom (jm_tess_heap_limit()), at
 * JM_TESS_TILER_B_PER_INDEX tiler heap bytes per index (VALK_TESS_BPI
 * overrides it, for measurements). */
static uint64_t
jm_tess_reserve_B(const struct panvk_cmd_buffer *cmdbuf)
{
   return jm_heap_budget(cmdbuf) / 2;
}

static uint64_t
jm_tess_rast_vertices(const struct panvk_cmd_buffer *cmdbuf)
{
   return MAX2(jm_tess_reserve_B(cmdbuf) / jm_heap_bytes_per_vertex(cmdbuf),
               1);
}

/* Poly heap bottom the prefix sum may take a tessellation draw's indices and
 * points (12 bytes per index) to: the indices the reserve allows, plus 1 MiB
 * for the batch's other poly heap users. */
static uint32_t
jm_tess_heap_limit(const struct panvk_cmd_buffer *cmdbuf, uint64_t heap_size)
{
   const uint64_t indices = jm_tess_max_indices(cmdbuf);
   return MIN2(indices * 12 + (1u << 20), MIN2(heap_size, UINT32_MAX));
}


/* LOCAL (Valkyrie, RP4-93): indices per patch (x16) seen for a TCS, learnt
 * from the draws' prefix sums (cmd_jm_tess_feedback()), to estimate a direct
 * draw's output before it runs. Keyed by the TCS shader pointer (never
 * dereferenced: a reused address only inherits an estimate). */
#define JM_TESS_STATS 64
#define JM_TESS_DEFAULT_IPP 96

struct jm_tess_feedback {
   uint32_t *out_draws;
   uintptr_t key;
   uint32_t patches;
};

static struct {
   uintptr_t key;
   uint32_t ipp_x16;
} jm_tess_stats[JM_TESS_STATS];
static simple_mtx_t jm_tess_stats_lock = SIMPLE_MTX_INITIALIZER;

static unsigned
jm_tess_stats_slot(uintptr_t key)
{
   return (unsigned)((key >> 4) ^ (key >> 12)) % JM_TESS_STATS;
}

/* Estimated indices of a direct tessellation draw of patches patches. */
static uint64_t
jm_tess_draw_indices(uintptr_t key, uint64_t patches)
{
   simple_mtx_lock(&jm_tess_stats_lock);
   const unsigned i = jm_tess_stats_slot(key);
   const uint32_t ipp_x16 = jm_tess_stats[i].key == key
                               ? jm_tess_stats[i].ipp_x16
                               : JM_TESS_DEFAULT_IPP * 16;
   simple_mtx_unlock(&jm_tess_stats_lock);
   /* 25% over what was seen. */
   return MAX2(patches * ipp_x16 * 5 / 64, 1);
}

void
panvk_per_arch(cmd_jm_tess_feedback)(struct panvk_cmd_buffer *cmdbuf)
{
   simple_mtx_lock(&jm_tess_stats_lock);
   util_dynarray_foreach(&cmdbuf->jm_tess_feedback, struct jm_tess_feedback,
                         f) {
      const uint32_t asked = f->out_draws[5];
      if (asked == UINT32_MAX || !f->patches)
         continue; /* not executed */
      const uint32_t ipp_x16 =
         (uint32_t)MIN2((uint64_t)asked * 16 / f->patches, UINT32_MAX / 2);
      const unsigned i = jm_tess_stats_slot(f->key);
      if (jm_tess_stats[i].key != f->key) {
         jm_tess_stats[i].key = f->key;
         jm_tess_stats[i].ipp_x16 = ipp_x16;
      } else {
         /* Follow increases at once, decreases slowly. */
         const uint32_t old = jm_tess_stats[i].ipp_x16;
         jm_tess_stats[i].ipp_x16 = MAX2(ipp_x16, old - old / 8);
      }
   }
   simple_mtx_unlock(&jm_tess_stats_lock);
   util_dynarray_clear(&cmdbuf->jm_tess_feedback);
}

/* LOCAL (Valkyrie, RP4-93): stages of a tessellation draw moved to the
 * front of its run (panvk_batch::jm_tess_pt). The JM job manager starts
 * the chain's jobs in order and waits for a job's dependencies before
 * starting it, so the stages of one draw (each waiting on the one before)
 * left the GPU mostly idle. Stage-major order lets every draw's stage s run
 * together. The compute stages only touch their own draw's buffers and
 * allocate from the poly heap with atomics; the rasterization (and GS) jobs
 * stay at the end in API order. VALK_TESS_NO_HOIST=1 turns it off. */
enum jm_tess_stage {
   JM_TESS_STAGE_SETUP,
   JM_TESS_STAGE_VS,
   JM_TESS_STAGE_TCS,
   JM_TESS_STAGE_COUNT,
   JM_TESS_STAGE_PREFIX,
   JM_TESS_STAGE_WITH_COUNTS,
   JM_TESS_STAGES,
};

static bool
jm_tess_hoist_enabled(void)
{
   static int on = -1;
   if (on < 0)
      on = !debug_get_bool_option("VALK_TESS_NO_HOIST", false);
   return on;
}

static uint64_t
jm_job_next(const struct mali_job_header_packed *h)
{
   return h->opaque[6] | ((uint64_t)h->opaque[7] << 32);
}

static void
jm_job_set_next(struct mali_job_header_packed *h, uint64_t next)
{
   h->opaque[6] = next;
   h->opaque[7] = next >> 32;
}

/* Start a run, unless one is open in the batch. Jobs other work appended
 * since the previous tessellation draw (draws of other pipelines and their
 * helper jobs) stay where they are: the compute stages moved before them
 * only read this draw's own buffers, the API's vertex, index, uniform and
 * storage data (which nothing in the batch may write without a pipeline
 * barrier, and a barrier ends the run) and allocate from the poly heap with
 * atomics. restart = the draw waits on a job of this batch (first_dep),
 * which must stay before its stages. */
static void
jm_tess_run_begin(struct panvk_cmd_buffer *cmdbuf, bool restart)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   void *tail = batch->vtc_jc.prev_job;

   if (batch->jm_tess_run && !restart)
      return;
   for (unsigned s = 0; s < JM_TESS_STAGES; s++)
      batch->jm_tess_pt[s] = tail;
   batch->jm_tess_run = true;
}

/* Move the jobs appended since old_tail (one stage of the current draw) to
 * the end of stage's region of the run. */
static void
jm_tess_hoist(struct panvk_cmd_buffer *cmdbuf, enum jm_tess_stage stage,
              void *old_tail_)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   struct pan_jc *jc = &batch->vtc_jc;
   struct mali_job_header_packed *old_tail = old_tail_;
   struct mali_job_header_packed *seg_last = jc->prev_job;
   struct mali_job_header_packed *at = batch->jm_tess_pt[stage];

   if (!old_tail || !at || seg_last == old_tail)
      return;

   if (jm_tess_hoist_enabled() && at != old_tail) {
      const uint64_t seg_first = jm_job_next(old_tail);
      jm_job_set_next(old_tail, 0);
      jm_job_set_next(seg_last, jm_job_next(at));
      jm_job_set_next(at, seg_first);
      jc->prev_job = old_tail;
   }

   /* Later stages with an empty region end where this one did. */
   for (unsigned t = stage; t < JM_TESS_STAGES; t++) {
      if (batch->jm_tess_pt[t] == at)
         batch->jm_tess_pt[t] = seg_last;
   }
}

static void
jm_tess_launch_kernels(struct panvk_cmd_buffer *cmdbuf,
                       struct panvk_tess_info ti, uint64_t tp_addr,
                       uint32_t groups, uint32_t heap_limit, unsigned *dep)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;
   struct panvk_precomp_ctx ctx = panvk_per_arch(precomp_cs)(cmdbuf);
   const uint32_t stride = groups * 64;

   for (unsigned pass = 0; pass < 2; pass++) {
      const enum poly_tess_mode mode =
         pass == 0 ? POLY_TESS_MODE_COUNT : POLY_TESS_MODE_WITH_COUNTS;
      const struct panlib_precomp_grid grid =
         panlib_1d_with_jm_deps(groups, *dep, 0);
      void *tail = batch->vtc_jc.prev_job;

      if (ti.mode == TESS_PRIMITIVE_ISOLINES) {
         const struct panlib_tess_isoline_args a = {.p = tp_addr,
                                                    .stride = stride};
         panlib_tess_isoline_struct(&ctx, grid, PANLIB_BARRIER_NONE, a, mode);
      } else if (ti.mode == TESS_PRIMITIVE_QUADS) {
         const struct panlib_tess_quad_args a = {.p = tp_addr,
                                                 .stride = stride};
         panlib_tess_quad_struct(&ctx, grid, PANLIB_BARRIER_NONE, a, mode);
      } else {
         const struct panlib_tess_tri_args a = {.p = tp_addr,
                                                .stride = stride};
         panlib_tess_tri_struct(&ctx, grid, PANLIB_BARRIER_NONE, a, mode);
      }
      *dep = batch->vtc_jc.job_index;
      jm_tess_hoist(cmdbuf,
                    pass == 0 ? JM_TESS_STAGE_COUNT
                              : JM_TESS_STAGE_WITH_COUNTS,
                    tail);

      if (pass == 0) {
         const struct panlib_jm_prefix_sum_tess_args a = {
            .p = tp_addr,
            .heap_limit = heap_limit,
         };
         tail = batch->vtc_jc.prev_job;
         /* Hoisted prefix sums would run side by side (see
          * panvk_batch::jm_tess_prefix_job). */
         panlib_jm_prefix_sum_tess_struct(
            &ctx, panlib_1d_with_jm_deps(1, *dep, batch->jm_tess_prefix_job),
            PANLIB_BARRIER_NONE, a);
         *dep = batch->vtc_jc.job_index;
         batch->jm_tess_prefix_job = *dep;
         jm_tess_hoist(cmdbuf, JM_TESS_STAGE_PREFIX, tail);
      }
   }
}

static void
jm_draw_tess(struct panvk_cmd_buffer *cmdbuf, struct panvk_draw_data *draw)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   struct panvk_cmd_graphics_state *gfx = &cmdbuf->state.gfx;
   const struct vk_dynamic_graphics_state *dyns =
      &cmdbuf->vk.dynamic_graphics_state;
   VkResult result;

   if (!gfx->tcs.shader || !gfx->vs.shader)
      return;

   const struct panvk_shader *tcs_shader = gfx->tcs.shader;
   const struct panvk_shader_variant *vs = panvk_sw_vs_variant(gfx->vs.shader);
   const struct panvk_shader_variant *tcs =
      panvk_shader_only_variant(tcs_shader);
   const struct panvk_tess_info ti = jm_tess_info(cmdbuf);
   const enum mesa_prim prim = jm_tess_prim(ti);
   /* With a GS, the TES runs as compute and the GS rasterizes. */
   const struct panvk_shader_variant *rast =
      gfx->gs.shader ? panvk_sw_vs_variant(gfx->tes.shader)
                     : get_hw_vs(cmdbuf);
   const uint32_t in_patch = dyns->ts.patch_control_points;
   const bool indirect = draw->info.indirect.buffer_dev_addr != 0;

   if (!in_patch)
      return;
   if (gfx->gs.shader ? !rast->bin_size
                      : !panvk_priv_mem_check_alloc(
                           prim == MESA_PRIM_POINTS ? rast->spds.pos_points
                                                    : rast->spds.pos_triangles))
      return;

   /* panvk_cmd_draw_indirect() splits multi-draws and applies the count. */
   assert(!indirect || (draw->info.indirect.draw_count <= 1 &&
                        !draw->info.indirect.count_buffer_dev_addr));

   uint32_t in_patches = 0, unrolled = 0;
   if (!indirect) {
      in_patches = draw->info.vertex.count / in_patch;
      const uint64_t u = (uint64_t)in_patches * draw->info.instance.count;
      if (!u)
         return;
      /* Also split a draw estimated past what a batch takes
       * (jm_tess_max_indices()), when it has instances to split. */
      const bool too_many_indices =
         draw->info.instance.count > 1 &&
         jm_tess_draw_indices((uintptr_t)tcs_shader, u) >
            jm_tess_max_indices(cmdbuf);
      if (u >= JM_TESS_MAX_PATCHES || too_many_indices) {
         /* The TES vertex ID is patch * POLY_TES_PATCH_ID_STRIDE + point
          * (32-bit): split the instances into draws of fewer patches. */
         uint32_t per_draw = (JM_TESS_MAX_PATCHES - 1) / MAX2(in_patches, 1);
         if (too_many_indices) {
            const uint64_t per_instance =
               jm_tess_draw_indices((uintptr_t)tcs_shader, in_patches);
            per_draw = MIN2(per_draw, MAX2(jm_tess_max_indices(cmdbuf) /
                                              per_instance, 1));
         }
         if (!per_draw) {
            mesa_logw_once("panvk/v9: tessellation draw of %u patches per "
                           "instance skipped (max %u)",
                           in_patches, JM_TESS_MAX_PATCHES - 1);
            return;
         }
         for (uint32_t i = 0; i < draw->info.instance.count; i += per_draw) {
            struct panvk_draw_data part = *draw;
            part.info.instance.base = draw->info.instance.base + i;
            part.info.instance.count =
               MIN2(per_draw, draw->info.instance.count - i);
            jm_draw_tess(cmdbuf, &part);
         }
         return;
      }
      unrolled = u;
   }

   gfx->fs.required = fs_required(gfx, dyns);

   if (indirect) {
      /* firstInstance is applied on the GPU (see jm_draw_indirect()). */
      gfx->vi.base_instance = 0;
      gfx_state_set_dirty(cmdbuf, BASE_INSTANCE);
   } else if (gfx->vi.base_instance != draw->info.instance.base) {
      gfx->vi.base_instance = draw->info.instance.base;
      gfx_state_set_dirty(cmdbuf, BASE_INSTANCE);
   }

   const uint64_t heap_state = panvk_priv_mem_dev_addr(dev->poly_heap.state);
   const uint64_t heap_base = dev->poly_heap.buffer->addr.dev;
   const uint64_t heap_size = dev->poly_heap.buffer->bo->size;

   /* Vertex parameters of the SW VS (as jm_prepare_poly()). */
   memset(&gfx->poly, 0, sizeof(gfx->poly));
   static const uint32_t wg1[3] = {1, 1, 1};
   struct poly_vertex_params *vp = &gfx->poly.vp;
   poly_vertex_params_init(vp, vs->info.outputs_written, wg1);
   vp->index_size_B = draw->info.index.index_size;

   if (draw->info.index.index_size && !indirect) {
      uint32_t range_el = draw->info.index.buffer_size /
                          draw->info.index.index_size;
      uint32_t offset_el = draw->info.index.offset /
                           draw->info.index.index_size;
      vp->index_buffer = poly_index_buffer(draw->info.index.buffer_dev_addr,
                                           range_el, offset_el,
                                           draw->info.index.index_size,
                                           PAN_SHADER_OOB_ADDRESS);
      vp->index_buffer_range_el = poly_index_buffer_range_el(range_el,
                                                             offset_el);
   }

   if (!indirect) {
      poly_vertex_params_set_draw(vp, draw->info.vertex.count,
                                  draw->info.instance.count);
      const uint64_t vb_size =
         ((uint64_t)draw->info.vertex.count * draw->info.instance.count +
          JM_GS_VS_OUT_PAD_VERTICES) *
         util_bitcount64(vs->info.outputs_written) * 16;
      if (vb_size > JM_GS_DIRECT_MAX_B) {
         mesa_logw_once("panvk/v9: tessellation draw too large, skipped");
         return;
      }
      struct pan_ptr vb = panvk_cmd_alloc_dev_mem(cmdbuf, desc, vb_size, 16);
      if (vb_size && !vb.gpu)
         return;
      vp->output_buffer = vb_size ? vb.gpu : PAN_SHADER_OOB_ADDRESS;
   }

   /* Tessellation parameters (as hk_upload_tess_params()). */
   struct poly_tess_params *tp = &gfx->poly.tp;
   *tp = (struct poly_tess_params){
      .heap = heap_state,
      .patch_coord_buffer = heap_base,
      .tcs_stride_el = tcs_shader->tcs.output_stride / 4,
      .input_patch_size = in_patch,
      .output_patch_size = tcs_shader->tcs.output_patch_size,
      .tcs_patch_constants = tcs_shader->tcs.nr_patch_outputs,
      .tcs_per_vertex_outputs = tcs_shader->tcs.per_vertex_outputs,
      .partitioning =
         ti.spacing == TESS_SPACING_EQUAL ? POLY_TESS_PARTITIONING_INTEGER
         : ti.spacing == TESS_SPACING_FRACTIONAL_ODD
            ? POLY_TESS_PARTITIONING_FRACTIONAL_ODD
            : POLY_TESS_PARTITIONING_FRACTIONAL_EVEN,
      .points_mode = ti.points,
      .isolines = ti.mode == TESS_PRIMITIVE_ISOLINES,
   };
   if (!tp->points_mode && !tp->isolines) {
      tp->ccw = ti.ccw ^ (dyns->ts.domain_origin ==
                          VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT);
   }

   struct pan_ptr out_draws = panvk_cmd_alloc_dev_mem(cmdbuf, desc, 24, 4);
   if (!out_draws.gpu)
      return;
   memset(out_draws.cpu, 0, 20);
   ((uint32_t *)out_draws.cpu)[5] = UINT32_MAX;
   tp->out_draws = out_draws.gpu;
   if (!indirect) {
      util_dynarray_append(&cmdbuf->jm_tess_feedback,
                           ((struct jm_tess_feedback){
                              .out_draws = out_draws.cpu,
                              .key = (uintptr_t)tcs_shader,
                              .patches = unrolled,
                           }));
      draw->jm_tess_idx_est =
         jm_tess_draw_indices((uintptr_t)tcs_shader, unrolled);
   }

   if (!indirect) {
      const uint64_t tcs_B = (uint64_t)unrolled * tp->tcs_stride_el * 4;
      struct pan_ptr tcs_out =
         panvk_cmd_alloc_dev_mem(cmdbuf, desc, MAX2(tcs_B, 16), 16);
      struct pan_ptr per_patch =
         panvk_cmd_alloc_dev_mem(cmdbuf, desc, (uint64_t)unrolled * 12, 16);
      if (!tcs_out.gpu || !per_patch.gpu)
         return;
      tp->tcs_buffer = tcs_out.gpu;
      tp->coord_allocs = per_patch.gpu;
      tp->counts = per_patch.gpu + (uint64_t)unrolled * 4;
      tp->point_counts = per_patch.gpu + (uint64_t)unrolled * 8;
      tp->patches_per_instance = in_patches;
      tp->nr_patches = unrolled;
   }

   struct pan_ptr vp_mem =
      panvk_cmd_upload_dev_mem(cmdbuf, desc, vp, sizeof(*vp), 8);
   struct pan_ptr tp_mem =
      panvk_cmd_upload_dev_mem(cmdbuf, desc, tp, sizeof(*tp), 8);
   if (!vp_mem.gpu || !tp_mem.gpu)
      return;
   gfx->poly.vp_addr = vp_mem.gpu;
   gfx->poly.tp_addr = tp_mem.gpu;
   gfx_state_set_dirty(cmdbuf, VS_PUSH_UNIFORMS);
   gfx_state_set_dirty(cmdbuf, TCS_PUSH_UNIFORMS);
   gfx_state_set_dirty(cmdbuf, TES_PUSH_UNIFORMS);

   draw->jm_poly_est = JM_TESS_POLY_EST;
   struct panvk_batch *prev_batch = cmdbuf->cur_batch;
   const bool reserved = prev_batch && prev_batch->jm_tess_reserved;
   draw->jm_rast_vertices = reserved ? 1 : jm_tess_rast_vertices(cmdbuf);

   result = prepare_draw(cmdbuf, draw);
   if (result != VK_SUCCESS)
      return;

   struct panvk_batch *batch = cmdbuf->cur_batch;
   if (!batch->jm_tess_reserved) {
      /* The batch changed under a draw charged as already reserved. */
      if (reserved && !dyns->rs.rasterizer_discard_enable)
         batch->jm_heap_est += jm_tess_rast_vertices(cmdbuf) *
                               jm_heap_bytes_per_vertex(cmdbuf);
      batch->jm_tess_reserved = true;
   }
   unsigned dep = 0;

   result = panvk_per_arch(cmd_init_poly_heap)(cmdbuf, &dep);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmdbuf->vk, result);
      return;
   }
   jm_tess_run_begin(cmdbuf, draw->jm_first_dep &&
                                draw->jm_first_dep_batch == batch);
   void *tail;

   if (indirect) {
      static const uint32_t no_grid[3] = {1, 1, 1};
      uint64_t vs_push = 0;
      struct pan_ptr vs_job = {0}, tcs_job = {0};

      if (vs->bin_size) {
         vs_job = jm_emit_gfx_cs(cmdbuf, vs, &gfx->vs.desc, no_grid, &vs_push);
         if (!vs_job.gpu)
            return;
      }
      if (tcs->bin_size) {
         tcs_job = jm_emit_gfx_cs(cmdbuf, tcs, &gfx->tcs.desc, no_grid, NULL);
         if (!tcs_job.gpu)
            return;
      }

      struct pan_ptr tcs_grid = panvk_cmd_alloc_dev_mem(cmdbuf, desc, 12, 4);
      if (!tcs_grid.gpu)
         return;

      uint64_t first_vertex_sysval = 0x8ull << 60;
      uint64_t first_instance_sysval = 0x8ull << 60;
      if (vs_job.gpu && shader_uses_sysval(vs, graphics, vs.first_vertex)) {
         first_vertex_sysval =
            vs_push + shader_remapped_sysval_offset(
                         vs, sysval_offset(graphics, vs.first_vertex));
      }
      if (vs_job.gpu && shader_uses_sysval(vs, graphics, vs.base_instance)) {
         first_instance_sysval =
            vs_push + shader_remapped_sysval_offset(
                         vs, sysval_offset(graphics, vs.base_instance));
      }

      const uint32_t attribs_mask = gfx->vi.attribs_changing_on_base_instance;
      uint64_t attribs_dev_addr = 0, attrib_infos_dev_addr = 0;
      if (attribs_mask) {
         struct pan_ptr infos = panvk_cmd_alloc_dev_mem(
            cmdbuf, desc,
            MAX_VS_ATTRIBS * sizeof(struct libpan_draw_helper_attrib_info), 8);
         if (!infos.gpu)
            return;

         struct libpan_draw_helper_attrib_info *info = infos.cpu;
         u_foreach_bit(i, attribs_mask) {
            const struct vk_vertex_attribute_state *attrib =
               &dyns->vi->attributes[i];
            info[i] = (struct libpan_draw_helper_attrib_info){
               .base_offset = attrib->offset,
               .stride = dyns->vi_binding_strides[attrib->binding],
            };
         }
         attribs_dev_addr = gfx->vs.desc.driver_set.dev_addr;
         attrib_infos_dev_addr = infos.gpu;
      }

      const struct panlib_jm_tess_setup_indirect_args setup = {
         .p = gfx->poly.tp_addr,
         .vp = gfx->poly.vp_addr,
         .draw = draw->info.indirect.buffer_dev_addr,
         .in_index_buffer = draw->info.index.buffer_dev_addr,
         .vs_job = vs_job.gpu,
         .tcs_job = tcs_job.gpu,
         .tcs_grid = tcs_grid.gpu,
         .first_vertex_sysval = first_vertex_sysval,
         .first_instance_sysval = first_instance_sysval,
         .attribs = attribs_dev_addr,
         .attrib_infos = attrib_infos_dev_addr,
         .attribs_mask = attribs_mask,
         .in_index_size_B = draw->info.index.index_size,
         .tcs_patches_per_wg = MAX2(tcs_shader->tcs.patches_per_wg, 1),
         .in_index_buffer_range_el =
            draw->info.index.index_size
               ? draw->info.index.buffer_size / draw->info.index.index_size
               : 0,
      };
      const unsigned first_dep =
         draw->jm_first_dep_batch == batch ? draw->jm_first_dep : 0;
      if (draw->jm_first_dep_batch && draw->jm_first_dep_batch != batch)
         batch->no_frag_dep = false;
      struct panvk_precomp_ctx ctx = panvk_per_arch(precomp_cs)(cmdbuf);
      tail = batch->vtc_jc.prev_job;
      panlib_jm_tess_setup_indirect_struct(
         &ctx, panlib_1d_with_jm_deps(1, dep, first_dep),
         PANLIB_BARRIER_JM_SUPPRESS_PREFETCH, setup);
      dep = batch->vtc_jc.job_index;
      /* A first_dep in this batch started a new run after it
       * (jm_tess_run_begin()), so the setup can move too. */
      jm_tess_hoist(cmdbuf, JM_TESS_STAGE_SETUP, tail);

      if (vs_job.gpu) {
         util_dynarray_append(&batch->jobs, vs_job.cpu);
         tail = batch->vtc_jc.prev_job;
         dep = pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_NOT_STARTED,
                              false, false, dep, 0, &vs_job, false);
         jm_tess_hoist(cmdbuf, JM_TESS_STAGE_VS, tail);
      }
      if (tcs_job.gpu) {
         util_dynarray_append(&batch->jobs, tcs_job.cpu);
         tail = batch->vtc_jc.prev_job;
         dep = pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_NOT_STARTED,
                              false, false, dep, 0, &tcs_job, false);
         jm_tess_hoist(cmdbuf, JM_TESS_STAGE_TCS, tail);
      }
   } else {
      const uint32_t vs_grid[3] = {draw->info.vertex.count,
                                   draw->info.instance.count, 1};
      const uint32_t tcs_grid[3] = {
         DIV_ROUND_UP(in_patches, MAX2(tcs_shader->tcs.patches_per_wg, 1)),
         draw->info.instance.count, 1};

      if (vs->bin_size) {
         tail = batch->vtc_jc.prev_job;
         dep = jm_launch_gfx_cs(cmdbuf, vs, &gfx->vs.desc, vs_grid, dep);
         if (!dep)
            return;
         jm_tess_hoist(cmdbuf, JM_TESS_STAGE_VS, tail);
      }
      if (tcs->bin_size) {
         tail = batch->vtc_jc.prev_job;
         dep = jm_launch_gfx_cs(cmdbuf, tcs, &gfx->tcs.desc, tcs_grid, dep);
         if (!dep)
            return;
         jm_tess_hoist(cmdbuf, JM_TESS_STAGE_TCS, tail);
      }
   }

   jm_tess_launch_kernels(cmdbuf, ti, gfx->poly.tp_addr,
                          indirect ? 64 : DIV_ROUND_UP(unrolled, 64),
                          jm_tess_heap_limit(cmdbuf, heap_size), &dep);

   /* With a GS: the GS indirect path over the tessellator's output, with
    * the TES compute variant as its vertex stage (jm_pre_gs_variant()). */
   if (gfx->gs.shader) {
      struct panvk_draw_data gs_draw = {
         .info = {
            .index.index_size = 4,
            .index.buffer_dev_addr = heap_base,
            .index.buffer_size = heap_size,
            .indirect.buffer_dev_addr = tp->out_draws,
            .indirect.draw_count = 1,
            .prim = prim,
         },
         .jm_views = draw->jm_views,
         .jm_first_dep = dep,
         .jm_first_dep_batch = batch,
         .jm_poly_batch = batch,
      };
      jm_draw_gs_indirect(cmdbuf, &gs_draw);
      return;
   }

   /* The rasterization draw of the TES hardware variant. */
   struct panvk_draw_data rast_draw = {
      .info = {
         .index.index_size = 4,
         .index.buffer_dev_addr = heap_base,
         .index.buffer_size = heap_size,
         .indirect.buffer_dev_addr = tp->out_draws,
         .indirect.draw_count = 1,
         .prim = prim,
      },
      .jm_views = draw->jm_views,
   };

   gfx_state_set_dirty(cmdbuf, VS_PUSH_UNIFORMS);
   jm_draw_indirect(cmdbuf, &rast_draw, dep);

   /* As jm_draw_gs_indirect(): a batch the rasterization draw moved to must
    * not reset the poly heap under it. */
   struct panvk_batch *rast_batch = rast_draw.jm_batch;
   if (rast_batch && rast_batch != batch && !rast_batch->jm_poly_heap_ready) {
      rast_batch->jm_poly_heap_ready = true;
      rast_batch->jm_poly_heap_job = 0;
      rast_batch->jm_poly_est = batch->jm_poly_est;
   }
}
#endif

#if PAN_ARCH == 9
/* LOCAL (Valkyrie, RP4-71): drawIndirectCount. Copy the maxDrawCount
 * commands into a packed buffer, with the ones at or past the GPU-side count
 * zeroed (panlib_jm_predicate_indirect, as Asahi's libagx_predicate_indirect),
 * then a NULL barrier job: jobs start in chain order, so every job of the
 * draws that follow starts after the copy completed. Returns the copy, or 0
 * on allocation failure. */
static uint64_t
jm_predicate_indirect(struct panvk_cmd_buffer *cmdbuf,
                      const struct panvk_draw_data *draw, uint32_t *stride)
{
   const bool indexed = draw->info.index.index_size != 0;
   const uint32_t words = indexed ? 5 : 4;
   const uint32_t max_draw_count = draw->info.indirect.draw_count;

   /* Each of the maxDrawCount commands is a full draw on the CPU side
    * (jobs, descriptors, a batch split every ~1K), whatever the count. */
   if (max_draw_count > 65536) {
      mesa_logw_once("panvk/v9: vkCmdDraw*IndirectCount with maxDrawCount "
                     "%u: every command up to maxDrawCount is emitted, "
                     "this is slow and uses a lot of memory",
                     max_draw_count);
   }

   struct pan_ptr out = panvk_cmd_alloc_dev_mem(
      cmdbuf, desc, (size_t)max_draw_count * words * sizeof(uint32_t), 4);
   if (!out.gpu)
      return 0;

   const struct panlib_jm_predicate_indirect_args args = {
      .out = out.gpu,
      .in = draw->info.indirect.buffer_dev_addr,
      .draw_count = draw->info.indirect.count_buffer_dev_addr,
      .max_draw_count = max_draw_count,
      .stride_el = draw->info.indirect.stride / 4,
   };
   struct panvk_precomp_ctx precomp_ctx = panvk_per_arch(precomp_cs)(cmdbuf);
   panlib_jm_predicate_indirect_struct(
      &precomp_ctx, panlib_1d(DIV_ROUND_UP(max_draw_count, 32)),
      PANLIB_BARRIER_NONE, args, indexed);

   struct panvk_batch *batch = cmdbuf->cur_batch;
   struct pan_ptr ptr = panvk_cmd_alloc_desc(cmdbuf, JOB_HEADER);
   if (!ptr.gpu)
      return 0;
   util_dynarray_append(&batch->jobs, ptr.cpu);
   pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_NULL, true, false, 0, 0, &ptr,
                  false);

   *stride = words * sizeof(uint32_t);
   return out.gpu;
}
#endif

static void
panvk_cmd_draw_indirect(struct panvk_cmd_buffer *cmdbuf,
                        struct panvk_draw_data *draw)
{
#if PAN_ARCH == 9
   if (jm_xfb_bind_gs(cmdbuf, draw->info.prim) != VK_SUCCESS)
      return;

   jm_merge_before_draw(cmdbuf);

   uint64_t cmds = draw->info.indirect.buffer_dev_addr;
   uint32_t stride = draw->info.indirect.stride;
   const struct panvk_batch *pred_batch = NULL;
   if (draw->info.indirect.count_buffer_dev_addr) {
      cmds = jm_predicate_indirect(cmdbuf, draw, &stride);
      if (!cmds)
         return;
      pred_batch = cmdbuf->cur_batch;
   }

   /* LOCAL (Valkyrie, RP4-71): pipeline statistics of all commands. */
   jm_draw_stats(cmdbuf, cmds, MAX2(draw->info.indirect.draw_count, 1),
                 stride, draw->info.prim);

   /* LOCAL (Valkyrie, RP4-71 M2): multiDrawIndirect on v9 = one indirect
    * draw per command, in order (each patches its own MALLOC_VERTEX job). */
   const uint32_t draw_count = MAX2(draw->info.indirect.draw_count, 1);
   for (uint32_t i = 0; i < draw_count; i++) {
      struct panvk_draw_data one = *draw;
      one.info.indirect.buffer_dev_addr = cmds + (uint64_t)i * stride;
      one.info.indirect.count_buffer_dev_addr = 0;
      one.info.indirect.draw_count = 1;

      if (cmdbuf->state.gfx.sysvals.vs.draw_id != i) {
         cmdbuf->state.gfx.sysvals.vs.draw_id = i;
         gfx_state_set_dirty(cmdbuf, VS_PUSH_UNIFORMS);
      }

      if (cmdbuf->state.gfx.tes.shader) /* LOCAL (Valkyrie, RP4-93) */
         jm_draw_tess(cmdbuf, &one);
      else if (cmdbuf->state.gfx.gs.shader)
         jm_draw_gs_indirect(cmdbuf, &one);
      else
         jm_draw_indirect(cmdbuf, &one, 0);

      /* A batch the loop split off reads the commands that
       * jm_predicate_indirect() wrote in an earlier batch: it must not run
       * ahead of it (vtc_indep, see panvk_queue_submit_batch()). */
      if (pred_batch && cmdbuf->cur_batch != pred_batch)
         cmdbuf->cur_batch->no_frag_dep = false;
   }

   if (cmdbuf->state.gfx.sysvals.vs.draw_id != 0) {
      cmdbuf->state.gfx.sysvals.vs.draw_id = 0;
      gfx_state_set_dirty(cmdbuf, VS_PUSH_UNIFORMS);
   }

   jm_pgq_draw(cmdbuf, &draw->info); /* LOCAL (Valkyrie, RP4-71) */
#else
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   const struct panvk_shader_variant *vs =
      get_hw_vs(cmdbuf);
   VkResult result;

   /* If there's no vertex shader, we can skip the draw. */
   if (!panvk_priv_mem_check_alloc(vs->rsd))
      return;

   /* Needs to be done before get_fs() is called because it depends on
    * fs.required being initialized. */
   cmdbuf->state.gfx.fs.required =
      fs_required(&cmdbuf->state.gfx, &cmdbuf->vk.dynamic_graphics_state);

   result = prepare_draw(cmdbuf, draw);
   if (result != VK_SUCCESS)
      return;

   struct panvk_batch *batch = cmdbuf->cur_batch;
   const struct vk_vertex_input_state *vi =
      cmdbuf->vk.dynamic_graphics_state.vi;

   unsigned init_heap_job_id;
   result = panvk_per_arch(cmd_init_poly_heap)(cmdbuf, &init_heap_job_id);
   if (result != VK_SUCCESS)
      return;

   unsigned copy_desc_job_id =
      draw->jobs.vertex_copy_desc.gpu
         ? pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_COMPUTE, false, false,
                          0, 0, &draw->jobs.vertex_copy_desc, false)
         : 0;

   if (draw->jobs.frag_copy_desc.gpu) {
      /* We don't need to add frag_copy_desc as a dependency because the
       * tiler job doesn't execute the fragment shader, the fragment job
       * will, and the tiler/fragment synchronization happens at the batch
       * level. */
      pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_COMPUTE, false, false, 0, 0,
                     &draw->jobs.frag_copy_desc, false);
   }

   uint32_t view_mask = cmdbuf->state.gfx.render.view_mask;
   assert(view_mask == 0 || util_bitcount(view_mask) <= batch->fb.layer_count);
   uint32_t enabled_layer_count = view_mask
                                     ? util_bitcount(view_mask)
                                     : cmdbuf->state.gfx.render.layer_count;

   struct panvk_precomp_ctx precomp_ctx = panvk_per_arch(precomp_cs)(cmdbuf);
   uint64_t index_min_max_res_ptr = 0;
   uint32_t job_before_indirect_helper = copy_desc_job_id;
   if (draw->info.index.index_size) {
      index_min_max_res_ptr =
         panvk_cmd_alloc_dev_mem(
            cmdbuf, desc,
            sizeof(struct libpan_draw_helper_index_min_max_result), 8)
            .gpu;
      const struct panlib_draw_index_minmax_search_helper_args args = {
         .index_buffer_ptr = draw->info.index.buffer_dev_addr,
         .cmd = draw->info.indirect.buffer_dev_addr,
         .min_ptr =
            index_min_max_res_ptr +
            offsetof(struct libpan_draw_helper_index_min_max_result, min),
         .max_ptr =
            index_min_max_res_ptr +
            offsetof(struct libpan_draw_helper_index_min_max_result, max),
      };

      struct libpan_draw_helper_index_min_max_result val = {
         .min = ((uint64_t)1 << (draw->info.index.index_size * 8)) - 1,
         .max = 0,
      };
      uint64_t *raw_val = (uint64_t *)&val;

      struct pan_ptr write_job =
         pan_pool_alloc_desc(&cmdbuf->desc_pool.base, WRITE_VALUE_JOB);

      pan_section_pack(write_job.cpu, WRITE_VALUE_JOB, PAYLOAD, payload) {
         payload.type = MALI_WRITE_VALUE_TYPE_IMMEDIATE_64;
         payload.address = index_min_max_res_ptr;
         payload.immediate_value = *raw_val;
      };

      unsigned write_job_id =
         pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_WRITE_VALUE, false, false,
                        0, copy_desc_job_id, &write_job, false);
      util_dynarray_append(&batch->jobs, write_job.cpu);

      const uint32_t index_count =
         draw->info.index.buffer_size / draw->info.index.index_size;
      uint32_t wg_count = DIV_ROUND_UP(index_count, 65536);
      assert(wg_count <= 65536);

      panlib_draw_index_minmax_search_helper_struct(
         &precomp_ctx, panlib_1d_with_jm_deps(wg_count, 0, write_job_id),
         PANLIB_BARRIER_NONE, args, util_logbase2(draw->info.index.index_size),
         draw->info.index.restart_enable);
      job_before_indirect_helper = batch->vtc_jc.job_index;
   }

   for (uint32_t i = 0; i < enabled_layer_count; i++) {
      const uint32_t layer = (view_mask != 0) ? u_bit_scan(&view_mask) : i;

      /* Force a new push uniform block to be allocated */
      gfx_state_set_dirty(cmdbuf, VS_PUSH_UNIFORMS);

      result = prepare_draw_layer(cmdbuf, draw, layer);
      if (result != VK_SUCCESS)
         return;

      assert(draw->info.indirect.buffer_dev_addr != 0 ||
             draw->info.index.index_size);

      uint32_t attrib_bufs_valid = vi->bindings_valid;
      uint32_t attribs_valid = vi->attributes_valid;
      uint64_t first_vertex_sysval = 0x8ull << 60;
      uint64_t first_instance_sysval = 0x8ull << 60;
      uint64_t raw_vertex_offset_sysval = 0x8ull << 60;
      if (shader_uses_sysval(vs, graphics, vs.first_vertex)) {
         first_vertex_sysval = cmdbuf->state.gfx.hw_vs.push_uniforms +
                               shader_remapped_sysval_offset(
                                  vs, sysval_offset(graphics, vs.first_vertex));
      }

      if (shader_uses_sysval(vs, graphics, vs.base_instance)) {
         first_instance_sysval =
            cmdbuf->state.gfx.hw_vs.push_uniforms +
            shader_remapped_sysval_offset(
               vs, sysval_offset(graphics, vs.base_instance));
      }

      if (shader_uses_sysval(vs, graphics, vs.raw_vertex_offset)) {
         raw_vertex_offset_sysval =
            cmdbuf->state.gfx.hw_vs.push_uniforms +
            shader_remapped_sysval_offset(
               vs, sysval_offset(graphics, vs.raw_vertex_offset));
      }

      enum panlib_barrier indirect_barrier =
         PANLIB_BARRIER_JM_SUPPRESS_PREFETCH;
      struct panlib_precomp_grid indirect_grid = panlib_1d_with_jm_deps(
         1, init_heap_job_id, job_before_indirect_helper);

      if (draw->info.indirect.buffer_dev_addr != 0 &&
          draw->info.index.index_size) {
         const struct panlib_draw_indexed_indirect_helper_args args = {
            .cmd = draw->info.indirect.buffer_dev_addr,
            .heap = panvk_priv_mem_dev_addr(dev->poly_heap.state),
            .index_buffer_ptr = draw->info.index.buffer_dev_addr,
            .index_min_max_res = index_min_max_res_ptr,
            .index_size = draw->info.index.index_size,
            .primitive_vertex_count =
               mesa_vertices_per_prim(draw->info.prim),
            .varying_bufs_descs = draw->varying_bufs,
            .attrib_bufs_descs = draw->vs.attribute_bufs,
            .attrib_bufs_infos = draw->indirect_info.attrib_bufs,
            .attrib_bufs_valid = attrib_bufs_valid,
            .attribs_valid = attribs_valid,
            .attribs_descs = draw->vs.attributes,
            .attribs_infos = draw->indirect_info.attribs,
            .first_vertex_sysval = first_vertex_sysval,
            .first_instance_sysval = first_instance_sysval,
            .raw_vertex_offset_sysval = raw_vertex_offset_sysval,
            .idvs_job = vs->info.vs.idvs ? draw->jobs.idvs.gpu : 0,
            .vertex_job = draw->jobs.vertex.gpu,
            .tiler_job = draw->jobs.tiler.gpu,
         };
         panlib_draw_indexed_indirect_helper_struct(&precomp_ctx, indirect_grid,
                                                    indirect_barrier, args);
      } else if (draw->info.indirect.buffer_dev_addr != 0) {
         const struct panlib_draw_indirect_helper_args args = {
            .cmd = draw->info.indirect.buffer_dev_addr,
            .primitive_vertex_count =
               mesa_vertices_per_prim(draw->info.prim),
            .heap = panvk_priv_mem_dev_addr(dev->poly_heap.state),
            .varying_bufs_descs = draw->varying_bufs,
            .attrib_bufs_descs = draw->vs.attribute_bufs,
            .attrib_bufs_infos = draw->indirect_info.attrib_bufs,
            .attrib_bufs_valid = attrib_bufs_valid,
            .attribs_valid = attribs_valid,
            .attribs_descs = draw->vs.attributes,
            .attribs_infos = draw->indirect_info.attribs,
            .first_vertex_sysval = first_vertex_sysval,
            .first_instance_sysval = first_instance_sysval,
            .raw_vertex_offset_sysval = raw_vertex_offset_sysval,
            .idvs_job = vs->info.vs.idvs ? draw->jobs.idvs.gpu : 0,
            .vertex_job = draw->jobs.vertex.gpu,
            .tiler_job = draw->jobs.tiler.gpu,
         };
         panlib_draw_indirect_helper_struct(&precomp_ctx, indirect_grid,
                                            indirect_barrier, args);
      } else {
         assert(false && "Invalid indirect draw");
      }

      /* Grab the index of the indirect helper job */
      uint32_t prev_job = batch->vtc_jc.job_index;

      if (vs->info.vs.idvs) {
         pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_INDEXED_VERTEX, false,
                        false, 0, prev_job, &draw->jobs.idvs, false);
      } else {
         unsigned vjob_id =
            pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_VERTEX, false, true, 0,
                           prev_job, &draw->jobs.vertex, false);

         if (draw->jobs.tiler.gpu != 0) {
            pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_TILER, false, false,
                           vjob_id, 0, &draw->jobs.tiler, false);
         }
      }
   }

   /*
    * We split every ~1024 indirect draw.
    * This is here for multiple reasons:
    * - The heap offset need to be reset at some point to avoid going outside of
    * bounds.
    * - It is possible to always end up with timeouts for batches with 4k draws
    * (see "dEQP-VK.api.command_buffers.many_indirect_draws_on_secondary") At
    * the same time, because of how TLS works on Mali, we should not split too
    * much as this will cause the TLS budget to go crazy.
    */
   if (batch->vtc_jc.job_index > (5 * 1024)) {
      panvk_per_arch(cmd_close_batch)(cmdbuf);
      batch = panvk_per_arch(cmd_open_batch)(cmdbuf);
      cmdbuf->state.uses_poly_heap = false;
   }

   clear_dirty_after_draw(cmdbuf);
#endif
}

static unsigned
padded_vertex_count(struct panvk_cmd_buffer *cmdbuf, uint32_t vertex_count,
                    uint32_t instance_count)
{
   if (instance_count == 1)
      return vertex_count;

   const struct panvk_shader_variant *vs =
      get_hw_vs(cmdbuf);
   bool idvs = vs->info.vs.idvs;

   /* Index-Driven Vertex Shading requires different instances to
    * have different cache lines for position results. Each vertex
    * position is 16 bytes and the Mali cache line is 64 bytes, so
    * the instance count must be aligned to 4 vertices.
    */
   if (idvs)
      vertex_count = ALIGN_POT(vertex_count, 4);

   return pan_padded_vertex_count(vertex_count);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdDraw)(VkCommandBuffer commandBuffer, uint32_t vertexCount,
                        uint32_t instanceCount, uint32_t firstVertex,
                        uint32_t firstInstance)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   if (instanceCount == 0 || vertexCount == 0)
      return;

   /* gl_BaseVertexARB is a signed integer, and it should expose the value of
    * firstVertex in a non-indexed draw. */
   assert(firstVertex < INT32_MAX);

   /* gl_BaseInstance is a signed integer, and it should expose the value of
    * firstInstnace. */
   assert(firstInstance < INT32_MAX);

#if PAN_ARCH == 9
   /* LOCAL (Valkyrie V5): cut draws larger than a tiler heap, see
    * jm_heap_budget(). */
   /* LOCAL (Valkyrie, RP4-72): with a GS, the rasterization draw's
    * vertices count (jm_draw_heap_vertices()); vertex ranges are then sized
    * in API vertices, max_indices rasterization vertices each at most. */
   uint64_t max_vertices = jm_heap_max_vertices(cmdbuf);
   const enum mesa_prim api_prim = panvk_get_client_prim(cmdbuf);
   const struct panvk_shader *api_gs = cmdbuf->state.gfx.gs.shader;
   uint32_t step, overlap;
   if (jm_draw_heap_vertices(cmdbuf, api_prim, vertexCount, instanceCount) >
       max_vertices) {
      bool inst_ok = jm_draw_instance_split_ok(cmdbuf);
      const uint64_t per_inst =
         jm_draw_heap_vertices(cmdbuf, api_prim, vertexCount, 1);
      if (inst_ok && per_inst && per_inst <= max_vertices) {
         uint32_t inst_step = max_vertices / per_inst;
         for (uint32_t i = 0; i < instanceCount; i += inst_step)
            panvk_per_arch(CmdDraw)(commandBuffer, vertexCount,
                                    MIN2(inst_step, instanceCount - i),
                                    firstVertex, firstInstance + i);
         return;
      }
      /* With divisor attributes the draw is not cut at all: vertex ranges
       * made the point-list attrib_divisor cases of draw.renderpass.instanced
       * fail (tested with a forced 64 KiB budget). */
      uint32_t per = 1;
      const uint64_t max_range =
         api_gs ? max_vertices / MAX2(api_gs->gs_info.max_indices, 1)
                : max_vertices;
      if (inst_ok && jm_draw_vertex_split(cmdbuf, false, max_range, &step,
                                          &overlap)) {
         for (uint32_t i = 0; i < instanceCount; i += per) {
            for (uint32_t v = 0; v + overlap < vertexCount; v += step)
               panvk_per_arch(CmdDraw)(
                  commandBuffer, MIN2(step + overlap, vertexCount - v), per,
                  firstVertex + v, firstInstance + i);
         }
         return;
      }
   }
#endif

   struct panvk_draw_data draw = {
      .info = {
         .vertex.base = firstVertex,
#if PAN_ARCH < 9
         .vertex.raw_offset = firstVertex,
#endif
         .vertex.count = vertexCount,
         .instance.base = firstInstance,
         .instance.count = instanceCount,
         .prim = panvk_get_client_prim(cmdbuf),
      },
      .vertex_range = vertexCount,
      .padded_vertex_count =
         padded_vertex_count(cmdbuf, vertexCount, instanceCount),
   };

   panvk_cmd_draw(cmdbuf, &draw);
}

#define INDEX_MINMAX(bits)                                                     \
   static void index_minmax_u##bits(const void *data, uint32_t count,         \
                                    bool restart, uint32_t *min,              \
                                    uint32_t *max)                            \
   {                                                                          \
      const uint##bits##_t *idx = data;                                       \
      for (uint32_t i = 0; i < count; i++) {                                  \
         if (restart && idx[i] == UINT##bits##_MAX)                           \
            continue;                                                         \
         *min = MIN2(*min, idx[i]);                                           \
         *max = MAX2(*max, idx[i]);                                           \
      }                                                                       \
   }

INDEX_MINMAX(8)
INDEX_MINMAX(16)
INDEX_MINMAX(32)

#if PAN_ARCH < 9
static bool
cmd_draw_indexed_cpu_bounds(struct panvk_cmd_buffer *cmdbuf,
                            uint32_t index_count, uint32_t instance_count,
                            uint32_t first_index, int32_t vertex_offset,
                            uint32_t first_instance)
{
   const struct panvk_instance *instance =
      to_panvk_instance(cmdbuf->vk.base.device->physical->instance);
   const struct panvk_buffer *buf = cmdbuf->state.gfx.ib.buf;
   const uint32_t isz = cmdbuf->state.gfx.ib.index_size;
   const VkBufferUsageFlags2 gpu_writes =
      VK_BUFFER_USAGE_2_TRANSFER_DST_BIT |
      VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT |
      VK_BUFFER_USAGE_2_STORAGE_TEXEL_BUFFER_BIT |
      VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT;

   if (!instance->drirc.performance.cpu_index_bounds)
      return false;

   if (!cmdbuf->one_time_submit || !buf || !buf->mem ||
       !buf->mem->addr.host || (buf->vk.usage & gpu_writes) ||
       (uint64_t)(first_index + index_count) * isz >
          cmdbuf->state.gfx.ib.size)
      return false;

   const uint8_t *idx = (const uint8_t *)buf->mem->addr.host + buf->mem_offset +
                        cmdbuf->state.gfx.ib.offset +
                        (uint64_t)first_index * isz;
   const bool restart =
      cmdbuf->vk.dynamic_graphics_state.ia.primitive_restart_enable;
   uint32_t min = UINT32_MAX, max = 0;

   if (isz == 4)
      index_minmax_u32(idx, index_count, restart, &min, &max);
   else if (isz == 2)
      index_minmax_u16(idx, index_count, restart, &min, &max);
   else
      index_minmax_u8(idx, index_count, restart, &min, &max);

   if (min > max)
      return true;

   const uint32_t range = max - min + 1;
   struct panvk_draw_data draw = {
      .info = {
         .index = panvk_draw_info_index(cmdbuf, first_index),
         .vertex.base = vertex_offset,
         .vertex.raw_offset = min + vertex_offset,
         .vertex.count = index_count,
         .instance.base = first_instance,
         .instance.count = instance_count,
         .prim = panvk_get_client_prim(cmdbuf),
      },
      .cpu_index_bounds = true,
      .vertex_range = range,
      .padded_vertex_count =
         padded_vertex_count(cmdbuf, range, instance_count),
   };

   panvk_cmd_draw(cmdbuf, &draw);
   return true;
}
#endif

#if PAN_ARCH == 9
/* LOCAL (Valkyrie, RP4-90): with nullDescriptor + maintenance6
 * (PANVK_DEBUG=dxvk) a null index buffer is legal and every index reads as 0.
 * v9 has no index buffer size to bound the fetch, so point the draw at a
 * zero-filled transient buffer of the size the draw reads. Indirect draws
 * have no CPU-known count: they get PANVK_NULL_IB_INDIRECT_BYTES (indices
 * past that would read past it). Returns false on allocation failure. */
#define PANVK_NULL_IB_INDIRECT_BYTES (1u << 20)

static bool
jm_bind_null_ib(struct panvk_cmd_buffer *cmdbuf, uint64_t bytes)
{
   if (cmdbuf->state.gfx.ib.buf)
      return true;

   bytes = MAX2(ALIGN_POT(bytes, 64), 64);
   if (bytes > UINT32_MAX)
      return false;

   struct pan_ptr zero = panvk_cmd_alloc_dev_mem(cmdbuf, desc, bytes, 64);
   if (!zero.gpu)
      return false;

   memset(zero.cpu, 0, bytes);
   cmdbuf->state.gfx.ib.dev_addr = zero.gpu;
   cmdbuf->state.gfx.ib.size = bytes;
   return true;
}
#endif

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdDrawIndexed)(VkCommandBuffer commandBuffer,
                               uint32_t indexCount, uint32_t instanceCount,
                               uint32_t firstIndex, int32_t vertexOffset,
                               uint32_t firstInstance)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   if (instanceCount == 0 || indexCount == 0)
      return;

   /* gl_BaseInstance is a signed integer, and it should expose the value of
    * firstInstnace. */
   assert(firstInstance < INT32_MAX);

#if PAN_ARCH == 9
   /* LOCAL (Valkyrie, RP4-90): null index buffer, see jm_bind_null_ib(). */
   if (!jm_bind_null_ib(cmdbuf, ((uint64_t)firstIndex + indexCount) *
                                   cmdbuf->state.gfx.ib.index_size))
      return;

   /* LOCAL (Valkyrie, RP4-90): robustBufferAccess2, a draw that reads past
    * the bound index range goes through the indirect path, whose helper
    * reads the indices past the range as 0 (panlib_draw_indexed_indirect_
    * helper()). */
   if (PANVK_DEBUG(DXVK) &&
       cmdbuf->vk.base.device->enabled_features.robustBufferAccess2 &&
       ((uint64_t)firstIndex + indexCount) * cmdbuf->state.gfx.ib.index_size >
          cmdbuf->state.gfx.ib.size) {
      struct pan_ptr cmd_mem = panvk_cmd_alloc_dev_mem(
         cmdbuf, desc, sizeof(VkDrawIndexedIndirectCommand), 4);
      if (!cmd_mem.gpu)
         return;
      *(VkDrawIndexedIndirectCommand *)cmd_mem.cpu =
         (VkDrawIndexedIndirectCommand){
            .indexCount = indexCount,
            .instanceCount = instanceCount,
            .firstIndex = firstIndex,
            .vertexOffset = vertexOffset,
            .firstInstance = firstInstance,
         };
      struct panvk_draw_data draw = {
         .info = {
            .index = panvk_draw_info_index(cmdbuf, 0),
            .indirect.buffer_dev_addr = cmd_mem.gpu,
            .indirect.draw_count = 1,
            .indirect.stride = sizeof(VkDrawIndexedIndirectCommand),
            .prim = panvk_get_client_prim(cmdbuf),
         },
      };
      panvk_cmd_draw_indirect(cmdbuf, &draw);
      return;
   }

   /* LOCAL (Valkyrie V5): cut draws larger than a tiler heap, see
    * jm_heap_budget(). */
   /* LOCAL (Valkyrie, RP4-72): GS draws as in CmdDraw. */
   uint64_t max_vertices = jm_heap_max_vertices(cmdbuf);
   const enum mesa_prim api_prim = panvk_get_client_prim(cmdbuf);
   const struct panvk_shader *api_gs = cmdbuf->state.gfx.gs.shader;
   uint32_t step, overlap;
   if (jm_draw_heap_vertices(cmdbuf, api_prim, indexCount, instanceCount) >
       max_vertices) {
      bool inst_ok = jm_draw_instance_split_ok(cmdbuf);
      const uint64_t per_inst =
         jm_draw_heap_vertices(cmdbuf, api_prim, indexCount, 1);
      if (inst_ok && per_inst && per_inst <= max_vertices) {
         uint32_t inst_step = max_vertices / per_inst;
         for (uint32_t i = 0; i < instanceCount; i += inst_step)
            panvk_per_arch(CmdDrawIndexed)(
               commandBuffer, indexCount, MIN2(inst_step, instanceCount - i),
               firstIndex, vertexOffset, firstInstance + i);
         return;
      }
      /* Not with divisor attributes, see CmdDraw. */
      uint32_t per = 1;
      const uint64_t max_range =
         api_gs ? max_vertices / MAX2(api_gs->gs_info.max_indices, 1)
                : max_vertices;
      if (inst_ok && jm_draw_vertex_split(cmdbuf, true, max_range, &step,
                                          &overlap)) {
         for (uint32_t i = 0; i < instanceCount; i += per) {
            for (uint32_t v = 0; v + overlap < indexCount; v += step)
               panvk_per_arch(CmdDrawIndexed)(
                  commandBuffer, MIN2(step + overlap, indexCount - v), per,
                  firstIndex + v, vertexOffset, firstInstance + i);
         }
         return;
      }
   }

   /* TODO: route through panvk_cmd_draw_indirect once the v9 draw-helper
    * kernels exist.
    */
   struct panvk_draw_data draw = {
      .info = {
         .index = panvk_draw_info_index(
            cmdbuf, firstIndex * cmdbuf->state.gfx.ib.index_size),
         .vertex.base = vertexOffset,
         .vertex.count = indexCount,
         .instance.base = firstInstance,
         .instance.count = instanceCount,
         .prim = panvk_get_client_prim(cmdbuf),
      },
      .vertex_range = indexCount,
      .padded_vertex_count =
         padded_vertex_count(cmdbuf, indexCount, instanceCount),
   };

   panvk_cmd_draw(cmdbuf, &draw);
#else
   if (cmd_draw_indexed_cpu_bounds(cmdbuf, indexCount, instanceCount,
                                   firstIndex, vertexOffset, firstInstance))
      return;

   struct pan_ptr indirect_index_alloc = panvk_cmd_alloc_dev_mem(
      cmdbuf, desc, sizeof(struct VkDrawIndexedIndirectCommand), 8);

   struct VkDrawIndexedIndirectCommand *indirect_index_alloc_ptr =
      indirect_index_alloc.cpu;

   *indirect_index_alloc_ptr = (struct VkDrawIndexedIndirectCommand){
      .indexCount = indexCount,
      .instanceCount = instanceCount,
      .firstIndex = firstIndex,
      .vertexOffset = vertexOffset,
      .firstInstance = firstInstance,
   };

   struct panvk_draw_data draw = {
      .info = {
         .index = panvk_draw_info_index(cmdbuf, 0),
         .indirect.buffer_dev_addr = indirect_index_alloc.gpu,
         .indirect.draw_count = 1,
         .indirect.stride = 0,
         .prim = panvk_get_client_prim(cmdbuf),
      },
   };

   panvk_cmd_draw_indirect(cmdbuf, &draw);
#endif
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdDrawIndirect)(VkCommandBuffer commandBuffer, VkBuffer _buffer,
                                VkDeviceSize offset, uint32_t drawCount,
                                uint32_t stride)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);
   VK_FROM_HANDLE(panvk_buffer, buffer, _buffer);

   if (drawCount == 0)
      return;

   /* v9 loops over the draws in panvk_cmd_draw_indirect() (multiDrawIndirect,
    * RP4-71 M2); older JM cannot support arbitrary draw count. */
   assert(PAN_ARCH == 9 || drawCount == 1);

   struct panvk_draw_data draw = {
      .info = {
         .indirect.buffer_dev_addr = panvk_buffer_gpu_ptr(buffer, offset),
         .indirect.draw_count = drawCount,
         .indirect.stride = stride,
         .prim = panvk_get_client_prim(cmdbuf),
      },
   };

   panvk_cmd_draw_indirect(cmdbuf, &draw);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdDrawIndexedIndirect)(VkCommandBuffer commandBuffer,
                                       VkBuffer _buffer, VkDeviceSize offset,
                                       uint32_t drawCount, uint32_t stride)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);
   VK_FROM_HANDLE(panvk_buffer, buffer, _buffer);

   /* Because we don't currently advertise nullDescriptor for JM, it is only
    * valid to draw with a null index buffer if the draw accesses 0 indices.
    * For direct draws, this is covered by checks on instancedCount and
    * indexCount. For indirect draws we need to add an additional check, under
    * the assumption that if the index buffer is null, the draw must be empty.
    */
   if (drawCount == 0)
      return;
#if PAN_ARCH == 9
   /* LOCAL (Valkyrie, RP4-90): nullDescriptor, see jm_bind_null_ib(). */
   if (!cmdbuf->state.gfx.ib.buf &&
       (!PANVK_DEBUG(DXVK) ||
        !jm_bind_null_ib(cmdbuf, PANVK_NULL_IB_INDIRECT_BYTES)))
      return;
#endif
   if (cmdbuf->state.gfx.ib.size == 0)
      return;

   /* v9 loops over the draws in panvk_cmd_draw_indirect() (multiDrawIndirect,
    * RP4-71 M2); older JM cannot support arbitrary draw count. */
   assert(PAN_ARCH == 9 || drawCount == 1);

   struct panvk_draw_data draw = {
      .info = {
         .index = panvk_draw_info_index(cmdbuf, 0),
         .indirect.buffer_dev_addr = panvk_buffer_gpu_ptr(buffer, offset),
         .indirect.draw_count = drawCount,
         .indirect.stride = stride,
         .prim = panvk_get_client_prim(cmdbuf),
      },
   };

   panvk_cmd_draw_indirect(cmdbuf, &draw);
}

#if PAN_ARCH == 9
/* LOCAL (Valkyrie, RP4-71): VK_EXT_transform_feedback, see
 * jm_xfb_query_active() for the scheme. */
VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdBindTransformFeedbackBuffersEXT)(
   VkCommandBuffer commandBuffer, uint32_t firstBinding, uint32_t bindingCount,
   const VkBuffer *pBuffers, const VkDeviceSize *pOffsets,
   const VkDeviceSize *pSizes)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   for (uint32_t i = 0; i < bindingCount; i++) {
      VK_FROM_HANDLE(panvk_buffer, buffer, pBuffers[i]);
      const uint32_t idx = firstBinding + i;
      uint64_t size = (pSizes && pSizes[i] != VK_WHOLE_SIZE)
                         ? pSizes[i]
                         : buffer->vk.size - pOffsets[i];

      assert(idx < 4);
      cmdbuf->state.gfx.xfb.addr[idx] =
         panvk_buffer_gpu_ptr(buffer, pOffsets[i]);
      /* libpoly's buffer-space math is signed 32-bit: maxTransformFeedback-
       * BufferSize = INT32_MAX. */
      cmdbuf->state.gfx.xfb.size[idx] = MIN2(size, INT32_MAX);
   }
}

static void
jm_xfb_counters(VkCommandBuffer commandBuffer, uint32_t firstCounterBuffer,
                uint32_t counterBufferCount, const VkBuffer *pCounterBuffers,
                const VkDeviceSize *pCounterBufferOffsets, bool begin)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);
   struct panvk_cmd_graphics_state *gfx = &cmdbuf->state.gfx;

   gfx->xfb.active = begin;

   if (!gfx->xfb.offsets) {
      struct pan_ptr mem = panvk_cmd_alloc_dev_mem(cmdbuf, desc, 16, 16);
      if (!mem.gpu) {
         vk_command_buffer_set_error(&cmdbuf->vk,
                                     VK_ERROR_OUT_OF_DEVICE_MEMORY);
         return;
      }
      memset(mem.cpu, 0, 16);
      gfx->xfb.offsets = mem.gpu;
   }

   uint64_t counters[4] = {0};
   bool any = false;
   for (uint32_t i = 0; pCounterBuffers && i < counterBufferCount; i++) {
      if (pCounterBuffers[i] == VK_NULL_HANDLE)
         continue;

      VK_FROM_HANDLE(panvk_buffer, buffer, pCounterBuffers[i]);
      const uint64_t offset =
         pCounterBufferOffsets ? pCounterBufferOffsets[i] : 0;
      assert(firstCounterBuffer + i < 4);
      counters[firstCounterBuffer + i] = panvk_buffer_gpu_ptr(buffer, offset);
      any = true;
   }

   /* End without counter buffers: nothing to store. */
   if (!begin && !any)
      return;

   struct panvk_batch *batch = jm_xfb_batch(cmdbuf);
   /* The offsets and counter buffers are updated in order across batches:
    * no vtc_indep (as the pre-GS program, see jm_launch_gs_pre()), or a
    * batch holding End and later non-XFB draws could store the offsets
    * before the previous batch's last pre-GS program has bumped them. */
   batch->no_frag_dep = false;
   struct panvk_precomp_ctx precomp_ctx = panvk_per_arch(precomp_cs)(cmdbuf);
   const struct panlib_precomp_grid grid =
      panlib_1d_with_jm_deps(1, batch->jm_xfb_last_job, 0);

   if (begin) {
      /* Counter values are clamped to the bound size (a garbage value would
       * make the GS write past the buffer); unbound buffers keep theirs. */
      uint32_t sizes[4];
      for (unsigned i = 0; i < 4; i++)
         sizes[i] = gfx->xfb.addr[i] ? gfx->xfb.size[i] : UINT32_MAX;
      const struct panlib_jm_xfb_begin_args args = {
         .offsets = gfx->xfb.offsets,
         .counter0 = counters[0],
         .counter1 = counters[1],
         .counter2 = counters[2],
         .counter3 = counters[3],
         .size0 = sizes[0],
         .size1 = sizes[1],
         .size2 = sizes[2],
         .size3 = sizes[3],
      };
      panlib_jm_xfb_begin_struct(&precomp_ctx, grid, PANLIB_BARRIER_NONE,
                                 args);
   } else {
      const struct panlib_jm_xfb_end_args args = {
         .offsets = gfx->xfb.offsets,
         .counter0 = counters[0],
         .counter1 = counters[1],
         .counter2 = counters[2],
         .counter3 = counters[3],
      };
      panlib_jm_xfb_end_struct(&precomp_ctx, grid, PANLIB_BARRIER_NONE, args);
   }

   batch->jm_xfb_last_job = batch->vtc_jc.job_index;
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdBeginTransformFeedbackEXT)(
   VkCommandBuffer commandBuffer, uint32_t firstCounterBuffer,
   uint32_t counterBufferCount, const VkBuffer *pCounterBuffers,
   const VkDeviceSize *pCounterBufferOffsets)
{
   jm_xfb_counters(commandBuffer, firstCounterBuffer, counterBufferCount,
                   pCounterBuffers, pCounterBufferOffsets, true);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdEndTransformFeedbackEXT)(
   VkCommandBuffer commandBuffer, uint32_t firstCounterBuffer,
   uint32_t counterBufferCount, const VkBuffer *pCounterBuffers,
   const VkDeviceSize *pCounterBufferOffsets)
{
   jm_xfb_counters(commandBuffer, firstCounterBuffer, counterBufferCount,
                   pCounterBuffers, pCounterBufferOffsets, false);
}

/* A 1-thread kernel turns the counter into a VkDrawIndirectCommand, then the
 * v9 indirect draw paths run it (waiting on the kernel). */
VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdDrawIndirectByteCountEXT)(
   VkCommandBuffer commandBuffer, uint32_t instanceCount,
   uint32_t firstInstance, VkBuffer counterBuffer,
   VkDeviceSize counterBufferOffset, uint32_t counterOffset,
   uint32_t vertexStride)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);
   VK_FROM_HANDLE(panvk_buffer, counter, counterBuffer);

   if (instanceCount == 0 || vertexStride == 0)
      return;

   struct panvk_draw_data draw = {
      .info = {
         .indirect.draw_count = 1,
         .indirect.stride = sizeof(VkDrawIndirectCommand),
         .prim = panvk_get_client_prim(cmdbuf),
      },
   };

   if (jm_xfb_bind_gs(cmdbuf, draw.info.prim) != VK_SUCCESS)
      return;

   jm_merge_before_draw(cmdbuf);

   struct pan_ptr cmd =
      panvk_cmd_alloc_dev_mem(cmdbuf, desc, sizeof(VkDrawIndirectCommand), 16);
   if (!cmd.gpu) {
      vk_command_buffer_set_error(&cmdbuf->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }

   struct panvk_batch *batch = jm_xfb_batch(cmdbuf);
   /* Reads a counter that an End of an earlier batch may store: no
    * vtc_indep (see jm_xfb_counters()). */
   batch->no_frag_dep = false;
   struct panvk_precomp_ctx precomp_ctx = panvk_per_arch(precomp_cs)(cmdbuf);
   const struct panlib_jm_xfb_byte_count_args args = {
      .out = cmd.gpu,
      .counter = panvk_buffer_gpu_ptr(counter, counterBufferOffset),
      .counter_offset = counterOffset,
      .vertex_stride = vertexStride,
      .instance_count = instanceCount,
      .first_instance = firstInstance,
   };
   panlib_jm_xfb_byte_count_struct(
      &precomp_ctx, panlib_1d_with_jm_deps(1, batch->jm_xfb_last_job, 0),
      PANLIB_BARRIER_NONE, args);
   batch->jm_xfb_last_job = batch->vtc_jc.job_index;

   /* Pipeline statistics of the generated command (a barrier job after the
    * kernel). */
   jm_draw_stats(cmdbuf, cmd.gpu, 1, sizeof(VkDrawIndirectCommand),
                 draw.info.prim);

   draw.info.indirect.buffer_dev_addr = cmd.gpu;
   draw.jm_first_dep = batch->vtc_jc.job_index;
   draw.jm_first_dep_batch = batch;

   if (cmdbuf->state.gfx.sysvals.vs.draw_id != 0) {
      cmdbuf->state.gfx.sysvals.vs.draw_id = 0;
      gfx_state_set_dirty(cmdbuf, VS_PUSH_UNIFORMS);
   }

   if (cmdbuf->state.gfx.gs.shader)
      jm_draw_gs_indirect(cmdbuf, &draw);
   else
      jm_draw_indirect(cmdbuf, &draw, draw.jm_first_dep);

   jm_pgq_draw(cmdbuf, &draw.info);
}

/* LOCAL (Valkyrie, RP4-71): drawIndirectCount, see jm_predicate_indirect(). */
VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdDrawIndirectCount)(VkCommandBuffer commandBuffer,
                                     VkBuffer _buffer, VkDeviceSize offset,
                                     VkBuffer countBuffer,
                                     VkDeviceSize countBufferOffset,
                                     uint32_t maxDrawCount, uint32_t stride)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);
   VK_FROM_HANDLE(panvk_buffer, buffer, _buffer);
   VK_FROM_HANDLE(panvk_buffer, count_buffer, countBuffer);

   if (maxDrawCount == 0)
      return;

   struct panvk_draw_data draw = {
      .info = {
         .indirect.buffer_dev_addr = panvk_buffer_gpu_ptr(buffer, offset),
         .indirect.count_buffer_dev_addr =
            panvk_buffer_gpu_ptr(count_buffer, countBufferOffset),
         .indirect.draw_count = maxDrawCount,
         .indirect.stride = stride,
         .prim = panvk_get_client_prim(cmdbuf),
      },
   };

   panvk_cmd_draw_indirect(cmdbuf, &draw);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdDrawIndexedIndirectCount)(VkCommandBuffer commandBuffer,
                                            VkBuffer _buffer,
                                            VkDeviceSize offset,
                                            VkBuffer countBuffer,
                                            VkDeviceSize countBufferOffset,
                                            uint32_t maxDrawCount,
                                            uint32_t stride)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);
   VK_FROM_HANDLE(panvk_buffer, buffer, _buffer);
   VK_FROM_HANDLE(panvk_buffer, count_buffer, countBuffer);

   /* Null index buffer: the draw must be empty, see CmdDrawIndexedIndirect. */
   if (maxDrawCount == 0)
      return;
#if PAN_ARCH == 9
   /* LOCAL (Valkyrie, RP4-90): nullDescriptor, see jm_bind_null_ib(). */
   if (!cmdbuf->state.gfx.ib.buf &&
       (!PANVK_DEBUG(DXVK) ||
        !jm_bind_null_ib(cmdbuf, PANVK_NULL_IB_INDIRECT_BYTES)))
      return;
#endif
   if (cmdbuf->state.gfx.ib.size == 0)
      return;

   struct panvk_draw_data draw = {
      .info = {
         .index = panvk_draw_info_index(cmdbuf, 0),
         .indirect.buffer_dev_addr = panvk_buffer_gpu_ptr(buffer, offset),
         .indirect.count_buffer_dev_addr =
            panvk_buffer_gpu_ptr(count_buffer, countBufferOffset),
         .indirect.draw_count = maxDrawCount,
         .indirect.stride = stride,
         .prim = panvk_get_client_prim(cmdbuf),
      },
   };

   panvk_cmd_draw_indirect(cmdbuf, &draw);
}
#endif

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdBeginRendering)(VkCommandBuffer commandBuffer,
                                  const VkRenderingInfo *pRenderingInfo)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);
   struct panvk_cmd_graphics_state *state = &cmdbuf->state.gfx;
   bool resuming = pRenderingInfo->flags & VK_RENDERING_RESUMING_BIT;

#if PAN_ARCH == 9
   if (!resuming && jm_merge_try(cmdbuf, pRenderingInfo)) {
      state->render.in_render_pass = true;
      return;
   }
#endif

   /* When resuming from a suspended pass, the state should be unchanged. */
   if (resuming && cmdbuf->cur_batch) {
      state->render.flags = pRenderingInfo->flags;
   } else {
      /* If we're not resuming, cur_batch should be NULL.  However, this
       * currently isn't true because of how events are implemented.
       *
       * XXX: Rewrite events to not close and open batch and add an assert here.
       */
#if PAN_ARCH == 9
      /* LOCAL (Valkyrie, valkyrie-perf2): continue the batch of the last
       * dispatch (state.jm_compute_open): it holds compute jobs only. Kept
       * open through cmd_init_render_state(), whose barrier keeps it. */
      bool fold = cmdbuf->state.jm_compute_open && cmdbuf->cur_batch &&
                  !resuming && !cmdbuf->cur_batch->fb.desc.gpu &&
                  !cmdbuf->cur_batch->frag_jc.first_job &&
                  !cmdbuf->cur_batch->vtc_jc.first_tiler;
#else
      bool fold = false;
#endif
      if (cmdbuf->cur_batch && !fold)
         panvk_per_arch(cmd_close_batch)(cmdbuf);

      panvk_per_arch(cmd_init_render_state)(cmdbuf, pRenderingInfo);

#if PAN_ARCH == 9
      if (fold && cmdbuf->cur_batch) {
         struct panvk_batch *batch = cmdbuf->cur_batch;
         struct pan_ptr ptr = panvk_cmd_alloc_desc(cmdbuf, JOB_HEADER);

         cmdbuf->state.jm_compute_open = false;
         if (ptr.gpu) {
            /* Jobs start in chain order: everything added from here on
             * starts after the compute jobs completed. */
            util_dynarray_append(&batch->jobs, ptr.cpu);
            pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_NULL, true, false,
                           0, 0, &ptr, false);
            /* The batch had no fragment job, so its chain waited for all
             * earlier work at submit; keep that. What barriers since the
             * dispatch asked of the next batch is covered by it. */
            batch->no_frag_dep = false;
            cmdbuf->state.jm_no_frag_dep = true;
            VALK_STAT_ADD(compute_folds, 1);
         } else {
            panvk_per_arch(cmd_close_batch)(cmdbuf);
         }
      } else if (fold) {
         cmdbuf->state.jm_compute_open = false;
      }
#endif
      cmdbuf->state.gfx.render.fb.needs_load = !resuming;
      state->render.fb_barrier_roa = 0;
#if PAN_ARCH == 9
      cmdbuf->state.jm_merge.sig_valid =
         !resuming &&
         jm_merge_sig(cmdbuf, pRenderingInfo, &cmdbuf->state.jm_merge.sig);
      cmdbuf->state.jm_merge.pv_carried = false;
#endif
   }

   if (!cmdbuf->cur_batch)
      panvk_per_arch(cmd_open_batch)(cmdbuf);

#if PAN_ARCH == 9
   if (!resuming && cmdbuf->state.jm_merge.sig_valid)
      jm_merge_record_clears(cmdbuf, pRenderingInfo);
#endif

   state->render.in_render_pass = true;
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdEndRendering2KHR)(
   VkCommandBuffer commandBuffer,
   UNUSED const VkRenderingEndInfoKHR *pRenderingEndInfo)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   cmdbuf->state.gfx.render.in_render_pass = false;

   if (!(cmdbuf->state.gfx.render.flags & VK_RENDERING_SUSPENDING_BIT)) {
      const struct pan_fb_load *fb_load = &cmdbuf->state.gfx.render.fb.load;
      bool always_load = fb_load->z.always || fb_load->s.always;
      for (unsigned rt = 0; rt < PAN_MAX_RTS; rt++) {
         if (fb_load->rts[rt].always)
            always_load = true;
      }

      if (always_load)
         panvk_per_arch(cmd_alloc_fb_desc)(cmdbuf);

      cmdbuf->state.gfx.render.fb.needs_store = true;

#if PAN_ARCH == 9
      /* Leave the batch open: the next pass may continue it (see
       * jm_merge_try()). Anything else closes it. */
      if (cmdbuf->state.jm_merge.sig_valid && cmdbuf->cur_batch &&
          !PANVK_DEBUG(NO_RP_MERGE)) {
         cmdbuf->state.jm_merge.open = true;
         VALK_STAT_ADD(rp_merge_ends, 1);
         return;
      }
#endif

      panvk_per_arch(cmd_close_batch)(cmdbuf);
      cmdbuf->cur_batch = NULL;
      panvk_per_arch(cmd_meta_resolve_attachments)(cmdbuf);
   }
}
