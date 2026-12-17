/*
 * Copyright © 2025 Arm Ltd.
 * Copyright © 2021 Collabora Ltd.
 * Copyright © 2019-2026 Google LLC
 *
 * Also derived from anv_pipeline.c which is
 * Copyright © 2015 Intel Corporation
 *
 * SPDX-License-Identifier: MIT
 */

#include "genxml/gen_macros.h"

#include "panvk_cmd_buffer.h"
#include "panvk_descriptor_set_layout.h"
#include "panvk_device.h"
#include "panvk_instance.h"
#include "panvk_mempool.h"
#include "panvk_nir.h"
#include "panvk_physical_device.h"
#include "panvk_sampler.h"
#include "panvk_shader.h"

#include "spirv/nir_spirv.h"
#include "util/memstream.h"
#include "util/mesa-blake3.h"
#include "util/shader_stats.h"
#include "util/u_dynarray.h"
#include "util/u_hexdump.h"
#include "util/u_memory.h"
#include "nir_builder.h"
#include "nir_conversion_builder.h"
#include "nir_deref.h"
#include "poly/nir/poly_nir.h"
#include "poly/geometry.h"
#include "poly/tessellator.h"

#include "shader_enums.h"
#include "vk_graphics_state.h"
#include "vk_nir_convert_ycbcr.h"
#include "vk_shader_module.h"
#include "vk_ycbcr_conversion.h"

#include "compiler/bifrost/bifrost_nir.h"
#include "compiler/bifrost/bifrost_compile.h"
#include "compiler/pan_compiler.h"
#include "compiler/pan_nir.h"
#include "pan_shader.h"

#include "vk_log.h"
#include "vk_pipeline.h"
#include "vk_pipeline_layout.h"
#include "vk_shader.h"
#include "vk_util.h"

#define FAU_WORD_COUNT 64

struct panvk_lower_sysvals_context {
   struct panvk_shader_variant *shader;
   const struct vk_graphics_pipeline_state *state;
};

static bool
panvk_lower_sysvals(nir_builder *b, nir_instr *instr, void *data)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   const struct panvk_lower_sysvals_context *ctx = data;
   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   unsigned bit_size = intr->def.bit_size;
   nir_def *val = NULL;
   b->cursor = nir_before_instr(instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_base_workgroup_id:
      val = load_sysval(b, compute, bit_size, base);
      break;
   case nir_intrinsic_load_num_workgroups:
      val = load_sysval(b, compute, bit_size, num_work_groups);
      break;
   case nir_intrinsic_load_workgroup_size:
      val = load_sysval(b, compute, bit_size, local_group_size);
      break;
   case nir_intrinsic_load_viewport_scale:
      val = load_sysval(b, graphics, bit_size, viewport.scale);
      break;
   case nir_intrinsic_load_viewport_offset:
      val = load_sysval(b, graphics, bit_size, viewport.offset);
      break;
   case nir_intrinsic_load_first_vertex:
      val = load_sysval(b, graphics, bit_size, vs.first_vertex);
      break;
   case nir_intrinsic_load_base_instance:
      val = load_sysval(b, graphics, bit_size, vs.base_instance);
      break;
   case nir_intrinsic_load_noperspective_varyings_pan:
      /* TODO: use a VS epilog specialized on constant noperspective_varyings
       * with VK_EXT_graphics_pipeline_libraries and VK_EXT_shader_object */
      assert(b->shader->info.stage == MESA_SHADER_VERTEX);
      val = load_sysval(b, graphics, bit_size, vs.noperspective_varyings);
      break;

#if PAN_ARCH < 9
   case nir_intrinsic_load_raw_vertex_offset:
      val = load_sysval(b, graphics, bit_size, vs.raw_vertex_offset);
      break;
   case nir_intrinsic_load_layer_id:
      assert(b->shader->info.stage == MESA_SHADER_FRAGMENT);
      val = load_sysval(b, graphics, bit_size, layer_id);
      break;
   case nir_intrinsic_load_view_index:
      assert(b->shader->info.stage != MESA_SHADER_COMPUTE);
      if (ctx->state->mv->view_mask == 0)
         val = nir_imm_zero(b, 1, 32);
      else
         val = load_sysval(b, graphics, bit_size, layer_id);
      break;
#else
   case nir_intrinsic_load_view_index:
      if (ctx->state->mv->view_mask == 0) {
         val = nir_imm_zero(b, 1, 32);
         break;
      } else if (b->shader->info.stage == MESA_SHADER_VERTEX ||
                 (PAN_ARCH == 9 &&
                  b->shader->info.stage != MESA_SHADER_FRAGMENT)) {
#if PAN_ARCH == 9
         /* JM has no view mask in the IDVS job: the draw is issued once per
          * view (see panvk_cmd_draw() in jm/panvk_vX_cmd_draw.c) and each
          * copy gets its view index through its own FAUs. With a geometry
          * shader the SW VS and GS compute jobs also run once per view
          * (jm_gs_per_view()) and read it the same way.
          */
         val = load_sysval(b, graphics, bit_size, layer_id);
         break;
#else
         /* On v14+ we have real multiview and view_index comes from a preload
          * in the vertex stage.  On v10-v13, view_index in vertex shaders
          * gets lowered away by nir_lower_multiview() so we should never see
          * it here.
          */
         assert(PAN_ARCH >= 14);
         return false;
#endif
      }

      /* For fragment shaders, it's the same as layer_id */
      assert(b->shader->info.stage == MESA_SHADER_FRAGMENT);
      FALLTHROUGH;

   case nir_intrinsic_load_layer_id:
      val = nir_load_frame_arg_pan(b);
      val = nir_extract_u8_imm(b, nir_u2u32(b, val), 0);
      break;
#endif

   case nir_intrinsic_load_draw_id:
      /* Multidraw is supported on v10. */
      if (PAN_ARCH >= 10)
         return false;

#if PAN_ARCH == 9
      /* LOCAL (Valkyrie, RP4-71 M2): v9 multiDrawIndirect issues one draw
       * per command and sets vs.draw_id for each (0 otherwise). */
      val = load_sysval(b, graphics, bit_size, vs.draw_id);
#else
      /* TODO: We only implement single-draw direct and indirect draws, so this
       * is sufficient. We'll revisit this when we get around to implementing
       * multidraw. */
      assert(b->shader->info.stage == MESA_SHADER_VERTEX);
      val = nir_imm_int(b, 0);
#endif
      break;

   case nir_intrinsic_load_printf_buffer_address:
      val = load_sysval(b, common, bit_size, printf_buffer_address);
      break;

   case nir_intrinsic_load_blend_descriptor_pan: {
      uint32_t loc = nir_intrinsic_base(intr);
      val = load_sysval(b, graphics, bit_size, fs.blend_descs[loc]);
      break;
   }

   case nir_intrinsic_load_input_attachment_target_pan: {
      const struct vk_input_attachment_location_state *ial =
         ctx->state ? ctx->state->ial : NULL;

      if (ial && nir_src_is_const(intr->src[0])) {
         uint32_t index = nir_src_as_uint(intr->src[0]);
         uint32_t depth_idx = ial->depth_att == MESA_VK_ATTACHMENT_NO_INDEX
                                 ? 0
                                 : ial->depth_att + 1;
         uint32_t stencil_idx = ial->stencil_att == MESA_VK_ATTACHMENT_NO_INDEX
                                   ? 0
                                   : ial->stencil_att + 1;
         uint32_t target = ~0;

         if (depth_idx == index || stencil_idx == index) {
            target = PANVK_ZS_ATTACHMENT;
         } else {
            for (unsigned i = 0; i < ial->color_attachment_count; i++) {
               if (ial->color_map[i] == MESA_VK_ATTACHMENT_UNUSED)
                  continue;

               if (ial->color_map[i] + 1 == index) {
                  target = PANVK_COLOR_ATTACHMENT(i);
                  break;
               }
            }
         }

         val = nir_imm_int(b, target);
      } else {
         nir_def *ia_info =
            load_sysval_entry(b, graphics, bit_size, iam, intr->src[0].ssa);

         val = nir_channel(b, ia_info, 0);
      }
      break;
   }

   case nir_intrinsic_load_input_attachment_conv_pan: {
      nir_def *ia_info =
         load_sysval_entry(b, graphics, bit_size, iam, intr->src[0].ssa);

      val = nir_channel(b, ia_info, 1);
      break;
   }

   case nir_intrinsic_load_ro_sink_address_poly:
      val = nir_imm_int64(b, PAN_SHADER_OOB_ADDRESS);
      break;

   case nir_intrinsic_load_vertex_param_buffer_poly:
      val = load_sysval(b, graphics, bit_size, poly.vertex_params);
      break;
   case nir_intrinsic_load_geometry_param_buffer_poly:
      val = load_sysval(b, graphics, bit_size, poly.geometry_params);
      break;
   /* LOCAL (Valkyrie, RP4-93) */
   case nir_intrinsic_load_tess_param_buffer_poly:
      val = load_sysval(b, graphics, bit_size, poly.tess_params);
      break;
   case nir_intrinsic_load_vs_outputs_poly: {
      /* The TCS reads the SW VS outputs: the mask is in the vertex params. */
      nir_def *vp = load_sysval(b, graphics, 64, poly.vertex_params);
      val = nir_load_global_constant(
         b, 1, 64,
         nir_iadd_imm(b, vp, offsetof(struct poly_vertex_params, outputs)),
         .align_mul = 8);
      break;
   }
   case nir_intrinsic_load_rasterization_stream:
      val = load_sysval(b, graphics, bit_size, poly.rasterization_stream);
      break;
   case nir_intrinsic_load_provoking_last:
      val = load_sysval(b, graphics, bit_size, poly.provoking_vertex);
      break;

   case nir_intrinsic_ro_to_rw_poly:
      /* LOCAL (Valkyrie, RP4-71): no read-only aliases on Mali. */
      val = intr->src[0].ssa;
      break;

   case nir_intrinsic_load_stat_query_address_poly:
      /* TODO: we don't support stat queries yet */
      val = nir_imm_int64(b, PAN_SHADER_OOB_ADDRESS);
      break;

   default:
      return false;
   }

   assert(val->num_components == intr->def.num_components);

   b->cursor = nir_after_instr(instr);
   nir_def_rewrite_uses(&intr->def, val);
   return true;
}

#if PAN_ARCH < 9
static bool
lower_layer_writes(nir_shader *nir)
{
   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      return false;

   nir_variable *layer_var = NULL;
   nir_variable *pos_var = NULL;

   nir_foreach_variable_with_modes(var, nir, nir_var_shader_out) {
      if (var->data.location == VARYING_SLOT_LAYER)
         layer_var = var;

      if (var->data.location == VARYING_SLOT_POS)
         pos_var = var;
   }

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (!layer_var || !pos_var)
      return nir_no_progress(impl);

   /* Clear nir_variable_data and make it a temporary */
   layer_var->data = (nir_variable_data) {
      .mode = nir_var_shader_temp,
   };

   nir_builder b = nir_builder_create(impl);
   nir_foreach_pred(block, impl->end_block) {
      b.cursor = nir_after_block_before_jump(block);

      nir_def *layer = nir_load_var(&b, layer_var);
      nir_def *ref_layer = load_sysval(&b, graphics, 32, layer_id);

      nir_push_if(&b, nir_ine(&b, layer, ref_layer));
      nir_def *inf_pos = nir_imm_vec4(&b, INFINITY, INFINITY, INFINITY, 1.0f);
      nir_store_var(&b, pos_var, inf_pos, 0xf);
      nir_pop_if(&b, NULL);
   }

   nir_progress(true, impl, nir_metadata_none);

   /* Finally, fix up any references to layer, which is now a temporary */
   nir_fixup_deref_modes(nir);

   return true;
}
#endif

#if PAN_ARCH == 9
/* Multiview on v9 (JM). The IDVS job has no view mask, so a multiview draw is
 * issued once per view, each copy binning into the tiler context of its view.
 * That context covers the single layer N (layer_count 1, layer_offset -N, see
 * cmd_init_layer_tiler_ctx()), which is how layered rendering already works
 * on v9 JM: the copy for layer N keeps the primitives whose gl_Layer is N.
 * So make the vertex shader of a multiview pipeline write gl_Layer =
 * gl_ViewIndex, which panvk_lower_sysvals() turns into the per-copy layer_id
 * sysval. Application shaders cannot write Layer in a multiview pipeline;
 * vk_meta's rectangle shader does, with the view each rectangle is for, and
 * is left alone.
 */
static bool
panvk_nir_lower_jm_multiview(nir_shader *nir)
{
   assert(nir->info.stage == MESA_SHADER_VERTEX);

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);

   nir_foreach_shader_out_variable(var, nir) {
      if (var->data.location == VARYING_SLOT_LAYER)
         return nir_no_progress(impl);
   }

   nir_variable *layer_var = nir_variable_create(
      nir, nir_var_shader_out, glsl_int_type(), "gl_Layer");
   layer_var->data.location = VARYING_SLOT_LAYER;
   layer_var->data.interpolation = INTERP_MODE_FLAT;

   nir_builder b = nir_builder_create(impl);
   nir_foreach_pred(block, impl->end_block) {
      b.cursor = nir_after_block_before_jump(block);
      nir_store_var(&b, layer_var, nir_load_view_index(&b), 0x1);
   }

   nir->info.outputs_written |= VARYING_BIT_LAYER;

   return nir_progress(true, impl, nir_metadata_control_flow);
}
#endif

#if PAN_ARCH >= 9
static bool
mark_all_access_non_uniform(nir_builder *b, nir_instr *instr, void *data)
{
   switch (instr->type) {
   case nir_instr_type_tex: {
      nir_tex_instr *tex = nir_instr_as_tex(instr);

      for (unsigned i = 0; i < tex->num_srcs; i++) {
         switch (tex->src[i].src_type) {
         case nir_tex_src_texture_offset:
         case nir_tex_src_texture_handle:
            tex->texture_non_uniform = true;
            break;

         case nir_tex_src_sampler_offset:
         case nir_tex_src_sampler_handle:
            tex->sampler_non_uniform = true;
            break;

         default:
            break;
         }
      }

      return true;
   }
   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);

      switch (intrin->intrinsic) {
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_load_ssbo:
      case nir_intrinsic_store_ssbo:
      case nir_intrinsic_ssbo_atomic:
      case nir_intrinsic_ssbo_atomic_swap:
      case nir_intrinsic_image_load:
      case nir_intrinsic_image_sparse_load:
      case nir_intrinsic_image_store:
      case nir_intrinsic_image_atomic:
      case nir_intrinsic_image_atomic_swap:
      case nir_intrinsic_image_size:
      case nir_intrinsic_image_samples:
      case nir_intrinsic_image_deref_load:
      case nir_intrinsic_image_deref_sparse_load:
      case nir_intrinsic_image_deref_store:
      case nir_intrinsic_image_deref_atomic:
      case nir_intrinsic_image_deref_atomic_swap:
      case nir_intrinsic_image_deref_levels:
      case nir_intrinsic_image_deref_size:
      case nir_intrinsic_image_deref_samples:
      case nir_intrinsic_image_deref_samples_identical:
         nir_intrinsic_set_access(
            intrin, nir_intrinsic_access(intrin) | ACCESS_NON_UNIFORM);
         return true;
      default:
         return false;
      }
   }
   default:
      return false;
   }
}
#endif

static bool
panvk_can_merge_workgroups(nir_shader *nir)
{
#if PAN_ARCH < 9
   return false;
#else
   if (!mesa_shader_stage_uses_workgroup(nir->info.stage))
      return false;

   bool allow_merging_workgroups = valhall_can_merge_workgroups(nir);

   /* With merged workgroups, we need to use different divergence analysis
    * options to take into account that threads from different workgroups
    * may be in the same subgroup */
   if (allow_merging_workgroups) {
      nir->options = pan_get_nir_shader_compiler_options(
         PAN_ARCH, MESA_SHADER_COMPUTE, true);
      /* Invalidate the old divergence analysis */
      nir_foreach_function_impl(impl, nir)
         nir_progress(true, impl, ~nir_metadata_divergence);

   }

   return allow_merging_workgroups;
#endif
}

static void
panvk_lower_non_uniform(nir_shader *nir, bool allow_merging_workgroups)
{
#if PAN_ARCH >= 9
   /* Accesses that were uniform in the source shader may now be
    * nonuniform. To handle this, we just flag everything as nonuniform and
    * then let nir_opt_non_uniform_access figure out which ones can really be
    * nonuniform based on divergence analysis.
    *
    * Workgroup merging is enabled from v9 (panvk_can_merge_workgroups), so
    * this must run on v9 too: without it, a buffer index that is uniform per
    * workgroup but differs between merged workgroups is used as if uniform.
    */
   if (allow_merging_workgroups)
      NIR_PASS(_, nir, nir_shader_instructions_pass,
               mark_all_access_non_uniform,
               nir_metadata_control_flow |
                  nir_metadata_live_defs |
                  nir_metadata_instr_index,
               NULL);
#endif

   /* nir_lower_non_uniform_access needs to run after lowering UBO and SSBO
    * IO. This means we run it after nir_lower_descriptors, which reads the
    * array indices, but it's okay because lower_descriptors treats all
    * dynamic indices the same. */
   enum nir_lower_non_uniform_access_type lower_non_uniform_access_types =
      nir_lower_non_uniform_ubo_access |
      nir_lower_non_uniform_ssbo_access |
      nir_lower_non_uniform_texture_access |
      nir_lower_non_uniform_texture_query |
      nir_lower_non_uniform_image_access |
      nir_lower_non_uniform_image_query |
      nir_lower_non_uniform_get_ssbo_size;
#if PAN_ARCH < 9
   lower_non_uniform_access_types |=
      nir_lower_non_uniform_texture_offset_access;
#endif

   /* In practice, most shaders do not have non-uniform-qualified accesses
    * thus a cheaper and likely to fail check is run first. */
   if (allow_merging_workgroups ||
       nir_has_non_uniform_access(nir, lower_non_uniform_access_types)) {
      NIR_PASS(_, nir, nir_opt_non_uniform_access);
      struct nir_lower_non_uniform_access_options opts = {
         .types = lower_non_uniform_access_types,
      };
      NIR_PASS(_, nir, nir_lower_non_uniform_access, &opts);
   }
}

static void
shared_type_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   assert(glsl_type_is_vector_or_scalar(type));

   uint32_t comp_size =
      glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   unsigned length = glsl_get_vector_elements(type);
   *size = comp_size * length, *align = comp_size * (length == 3 ? 4 : length);
}

static inline nir_address_format
panvk_buffer_ubo_addr_format(VkPipelineRobustnessBufferBehaviorEXT robustness)
{
   switch (robustness) {
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT:
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT:
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT:
      return PAN_ARCH < 9 ? nir_address_format_32bit_index_offset
                           : nir_address_format_vec2_index_32bit_offset;
   default:
      UNREACHABLE("Invalid robust buffer access behavior");
   }
}

static inline nir_address_format
panvk_buffer_ssbo_addr_format(VkPipelineRobustnessBufferBehaviorEXT robustness)
{
   switch (robustness) {
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT:
      return PAN_ARCH < 9 ? nir_address_format_64bit_global_32bit_offset
                           : nir_address_format_vec2_index_32bit_offset;
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT:
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT:
      return PAN_ARCH < 9 ? nir_address_format_64bit_bounded_global
                           : nir_address_format_vec2_index_32bit_offset;
   default:
      UNREACHABLE("Invalid robust buffer access behavior");
   }
}

static const nir_shader_compiler_options *
panvk_get_nir_options(UNUSED struct vk_physical_device *vk_pdev,
                      mesa_shader_stage stage,
                      UNUSED const struct vk_pipeline_robustness_state *rs)
{
   return pan_get_nir_shader_compiler_options(PAN_ARCH, stage, false);
}

static struct spirv_to_nir_options
panvk_get_spirv_options(UNUSED struct vk_physical_device *vk_pdev,
                        UNUSED mesa_shader_stage stage,
                        const struct vk_pipeline_robustness_state *rs)
{
   return (struct spirv_to_nir_options){
      .ubo_addr_format = panvk_buffer_ubo_addr_format(rs->uniform_buffers),
      .ssbo_addr_format = panvk_buffer_ssbo_addr_format(rs->storage_buffers),
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .shared_addr_format = nir_address_format_32bit_offset,
      .min_ubo_alignment = 16,
      .min_ssbo_alignment = 16,
      .debug_info = pan_want_debug_info(PAN_ARCH),
   };
}

#define CONST_STORE_RUN_MIN 1024

struct const_store_run {
   nir_deref_instr *parent;
   uint64_t first_index;
   unsigned bit_size;
   enum gl_access_qualifier access;
   struct util_dynarray stores;
};

static bool
const_store_run_extends(const struct const_store_run *run,
                        nir_intrinsic_instr *store, nir_deref_instr *dst)
{
   unsigned count =
      util_dynarray_num_elements(&run->stores, nir_intrinsic_instr *);

   return count && nir_deref_instr_parent(dst) == run->parent &&
          nir_src_as_uint(dst->arr.index) == run->first_index + count &&
          store->src[1].ssa->bit_size == run->bit_size &&
          nir_intrinsic_access(store) == run->access;
}

static bool
lower_const_store_run(nir_function_impl *impl, struct const_store_run *run)
{
   unsigned count =
      util_dynarray_num_elements(&run->stores, nir_intrinsic_instr *);
   if (count < CONST_STORE_RUN_MIN)
      return false;

   nir_shader *nir = impl->function->shader;
   unsigned elem_size = run->bit_size / 8;
   unsigned base = ALIGN_POT(nir->constant_data_size, 16);
   unsigned size = base + count * elem_size;

   nir->constant_data = rerzalloc_size(nir, nir->constant_data,
                                       nir->constant_data_size, size);
   nir->constant_data_size = size;

   uint8_t *data = (uint8_t *)nir->constant_data + base;
   util_dynarray_foreach(&run->stores, nir_intrinsic_instr *, store) {
      uint64_t val = nir_src_as_uint((*store)->src[1]);
      memcpy(data, &val, elem_size);
      data += elem_size;
   }

   nir_intrinsic_instr *last =
      *util_dynarray_top_ptr(&run->stores, nir_intrinsic_instr *);
   nir_builder b = nir_builder_at(nir_after_instr(&last->instr));

   nir_variable *i = nir_local_variable_create(impl, glsl_uint_type(), NULL);
   nir_store_var(&b, i, nir_imm_int(&b, 0), 1);
   nir_push_loop(&b);
   {
      nir_def *index = nir_load_var(&b, i);
      nir_break_if(&b, nir_uge_imm(&b, index, count));

      nir_def *val = nir_load_constant(
         &b, 1, run->bit_size, nir_imul_imm(&b, index, elem_size),
         .base = base, .range = count * elem_size, .align_mul = elem_size);
      nir_deref_instr *dst = nir_build_deref_array(
         &b, run->parent, nir_iadd_imm(&b, index, run->first_index));
      nir_store_deref_with_access(&b, dst, val, 1, run->access);
      nir_store_var(&b, i, nir_iadd_imm(&b, index, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   util_dynarray_foreach(&run->stores, nir_intrinsic_instr *, store)
      nir_instr_remove(&(*store)->instr);

   return true;
}

/* vtn turns an SPV_KHR_constant_data copy into one store per element, and
 * long runs of those blow up the Bifrost scheduler. Copy from constant data
 * in a loop instead.
 */
static bool
panvk_lower_const_store_runs(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   struct util_dynarray runs = UTIL_DYNARRAY_INIT;
   struct const_store_run run = {.stores = UTIL_DYNARRAY_INIT};

   nir_foreach_block(block, impl) {
      /* A run must stay in one block: the loop replacing it goes after its
       * last store, so stores from an earlier block would become conditional
       * on (or repeated by) the control flow in between. */
      if (util_dynarray_num_elements(&run.stores, nir_intrinsic_instr *))
         util_dynarray_append(&runs, run);
      run = (struct const_store_run){.stores = UTIL_DYNARRAY_INIT};

      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_load_const ||
             instr->type == nir_instr_type_deref)
            continue;

         nir_intrinsic_instr *store = NULL;
         nir_deref_instr *dst = NULL;
         if (instr->type == nir_instr_type_intrinsic) {
            store = nir_instr_as_intrinsic(instr);
            /* Booleans (1-bit) have no byte size in constant data. */
            if (store->intrinsic == nir_intrinsic_store_deref &&
                store->num_components == 1 &&
                store->src[1].ssa->bit_size >= 8 &&
                nir_src_is_const(store->src[1]))
               dst = nir_src_as_deref(store->src[0]);
         }

         if (dst && dst->deref_type == nir_deref_type_array &&
             nir_src_is_const(dst->arr.index)) {
            if (const_store_run_extends(&run, store, dst)) {
               util_dynarray_append(&run.stores, store);
               continue;
            }

            if (util_dynarray_num_elements(&run.stores,
                                           nir_intrinsic_instr *))
               util_dynarray_append(&runs, run);

            run = (struct const_store_run){
               .parent = nir_deref_instr_parent(dst),
               .first_index = nir_src_as_uint(dst->arr.index),
               .bit_size = store->src[1].ssa->bit_size,
               .access = nir_intrinsic_access(store),
               .stores = UTIL_DYNARRAY_INIT,
            };
            util_dynarray_append(&run.stores, store);
            continue;
         }

         if (util_dynarray_num_elements(&run.stores, nir_intrinsic_instr *))
            util_dynarray_append(&runs, run);
         run = (struct const_store_run){.stores = UTIL_DYNARRAY_INIT};
      }
   }
   if (util_dynarray_num_elements(&run.stores, nir_intrinsic_instr *))
      util_dynarray_append(&runs, run);

   bool progress = false;
   util_dynarray_foreach(&runs, struct const_store_run, r) {
      progress |= lower_const_store_run(impl, r);
      util_dynarray_fini(&r->stores);
   }
   util_dynarray_fini(&runs);

   return nir_progress(progress, impl, nir_metadata_none);
}

#if PAN_ARCH == 9
static bool
panvk_add_base_instance(nir_builder *b, nir_intrinsic_instr *intr,
                        UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_instance_id)
      return false;

   b->cursor = nir_after_instr(&intr->instr);
   nir_def *idx = nir_iadd(b, &intr->def,
                           nir_load_base_instance(b));
   nir_def_rewrite_uses_after(&intr->def, idx);
   return true;
}
#endif

#if PAN_ARCH == 9
static bool
panvk_nir_has_loop(nir_function_impl *impl)
{
   nir_foreach_block(block, impl) {
      if (nir_block_get_following_loop(block))
         return true;
   }
   return false;
}

/* LOCAL (Valkyrie, RP4-22): v9 (pre-v13) Mali runs vertex shader lanes for
 * vertex IDs the draw never references: IDVS shades vertex IDs in aligned
 * groups of 4, so a draw whose highest vertex ID is 8280 also runs 8281..8283
 * (measured with tools/vkbench/probes/trapprobe, research/valkyrie-rp4-22.md).
 * Their outputs are thrown away, but their attribute fetches past the end of
 * the vertex buffers return 0, and a loop whose bound comes from an attribute
 * (dEQP-VK.glsl.loops.special.do_while_dynamic_iterations.dowhile_trap_vertex)
 * then never ends and the vertex job hangs. Upstream lists that case as
 * expected Crash on G610/G720 and stops exposing vertex stores before v13 for
 * the same reason.
 *
 * Wrap the body of vertex shaders that can run unbounded (loops) or have side
 * effects in a check of the vertex ID against per-draw bounds (sysvals, see
 * panvk_graphics_sysvals::vs). A shader without loops always ends, and the
 * extra lanes' outputs are never read, so such shaders are left alone (no
 * cost for the common case). The attribute bound is only used without
 * vertex-input robustness: with it, a real vertex may fetch out of bounds and
 * must still run.
 *
 * The same guard keeps the side effects of vertex shaders that write memory
 * (vertexPipelineStoresAndAtomics, exposed on v9 by Valkyrie) to the vertices
 * of the draw: exact for non-indexed draws, [min index, max index] for indexed
 * ones (a GPU pass computes it, see vertex_range_min). An index the draw skips
 * inside that range can still run if it shares a group of 4 with one it uses.
 */
static bool
panvk_lower_vs_vertex_guard(nir_shader *nir, bool robust_vertex_inputs)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);

   if (!panvk_nir_has_loop(impl) && !nir->info.writes_memory)
      return nir_no_progress(impl);

   nir_cf_list body;
   nir_cf_list_extract(&body, &impl->body);

   nir_builder b = nir_builder_at(nir_after_impl(impl));
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *min = load_sysval(&b, graphics, 32, vs.vertex_range_min);
   nir_def *max = load_sysval(&b, graphics, 32, vs.vertex_range_max);
   nir_def *alive = nir_iand(&b, nir_uge(&b, vid, min), nir_uge(&b, max, vid));

   if (!robust_vertex_inputs) {
      nir_def *attrib_max = load_sysval(&b, graphics, 32, vs.vertex_attrib_max);
      alive = nir_iand(&b, alive, nir_uge(&b, attrib_max, vid));
   }

   nir_if *nif = nir_push_if(&b, alive);
   nir_cf_reinsert(&body, b.cursor);
   b.cursor = nir_after_cf_list(&nif->then_list);
   nir_pop_if(&b, nif);

   nir_progress(true, impl, nir_metadata_none);
   nir_shader_gather_info(nir, impl);
   return true;
}
#endif

#if PAN_ARCH == 9
/* LOCAL (Valkyrie, RP4-90): robustBufferAccess2 for vertex attributes under
 * PANVK_DEBUG=dxvk. The v9 attribute fetch is bounded by the BUFFER
 * descriptor, but its out-of-range value is not Vulkan's (OBS robprobe 12-16:
 * (0,0,0,0) for formats without alpha, (0,0,0,1) for formats with alpha; a
 * null vertex buffer the same). Vulkan wants zero with the format's missing
 * components, i.e. (0,0,0,1) without alpha and (0,0,0,0) with. The shader
 * does not know the formats (dynamic vertex input), so the draw passes per
 * attribute the first out-of-range fetch index and an alpha bit (sysvals
 * vs.attrib_limit / vs.attrib_flags, filled in cmd_prepare_draw_sysvals) and
 * every load_input is replaced by that value out of range. HW VS variant
 * only (the SW VS of GS/XFB draws keeps the hardware value). */
static bool
panvk_v9_lower_robust_vs_input(nir_builder *b, nir_intrinsic_instr *intr,
                               UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_input ||
       intr->def.bit_size > 32 || !nir_src_is_const(intr->src[0]))
      return false;

   const nir_io_semantics io = nir_intrinsic_io_semantics(intr);
   const unsigned loc = io.location + nir_src_as_uint(intr->src[0]);
   if (loc < VERT_ATTRIB_GENERIC0 ||
       loc - VERT_ATTRIB_GENERIC0 >= MAX_VS_ATTRIBS)
      return false;
   const unsigned a = loc - VERT_ATTRIB_GENERIC0;

   b->cursor = nir_after_instr(&intr->instr);
   nir_def *flags = load_sysval(b, graphics, 32, vs.attrib_flags);
   nir_def *limit = load_sysval(b, graphics, 32, vs.attrib_limit[a]);
   nir_def *per_inst = nir_i2b(b, nir_iand_imm(b, flags, 1u << a));
   nir_def *id =
      nir_bcsel(b, per_inst, nir_load_instance_id(b), nir_load_raw_vertex_id(b));
   nir_def *in = nir_ult(b, id, limit);

   const unsigned bit_size = intr->def.bit_size;
   const bool is_float = nir_alu_type_get_base_type(
                            nir_intrinsic_dest_type(intr)) == nir_type_float;
   nir_def *one = is_float ? nir_imm_floatN_t(b, 1.0, bit_size)
                           : nir_imm_intN_t(b, 1, bit_size);
   nir_def *zero = nir_imm_zero(b, 1, bit_size);
   nir_def *no_alpha = nir_i2b(b, nir_iand_imm(b, flags, 1u << (16 + a)));

   nir_def *comps[NIR_MAX_VEC_COMPONENTS];
   const unsigned first = nir_intrinsic_component(intr);
   for (unsigned i = 0; i < intr->def.num_components; i++) {
      nir_def *oob = first + i == 3 ? nir_bcsel(b, no_alpha, one, zero) : zero;
      comps[i] = nir_bcsel(b, in, nir_channel(b, &intr->def, i), oob);
   }
   nir_def *res = nir_vec(b, comps, intr->def.num_components);
   nir_def_rewrite_uses_after(&intr->def, res);
   return true;
}

static bool
panvk_v9_lower_robust_vs_inputs(nir_shader *nir)
{
   return nir_shader_intrinsics_pass(nir, panvk_v9_lower_robust_vs_input,
                                     nir_metadata_control_flow, NULL);
}
#endif

/* LOCAL (Valkyrie, RP4-90 debug knob): VALK_NANSCRUB=SPEC replaces
 * NaN/Inf in fragment shader colour outputs by 0, in the FS whose SPIR-V
 * blake3 matches SPEC (see panvk_nanscrub()). Used to find which pass makes
 * the non-finite values behind Heaven's black blocks. Unset = no change. The test is on the bits, so
 * no float fast-math rule can fold it away. */
static bool
panvk_nanscrub_store(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_deref)
      return false;
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   if (!nir_deref_mode_is(deref, nir_var_shader_out))
      return false;
   nir_variable *var = nir_deref_instr_get_variable(deref);
   if (!var || var->data.location < FRAG_RESULT_DATA0 ||
       glsl_get_base_type(deref->type) != GLSL_TYPE_FLOAT)
      return false;
   nir_def *v = intr->src[1].ssa;
   if (v->bit_size != 32)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *exp = nir_iand_imm(b, v, 0x7f800000);
   nir_def *ok = nir_ine_imm(b, exp, 0x7f800000);
   /* mark:SHIFT mode: a bright marker colour from 3 bits of the hash byte
    * instead of 0, so the blur that spreads the value shows which shader made
    * it (bit0 -> R, bit1 -> G, bit2 -> B, 1e4 when set). */
   nir_def *repl = nir_imm_zero(b, v->num_components, 32);
   const uint32_t *mark = data;
   if (mark) {
      nir_def *c[4];
      for (unsigned i = 0; i < 4; i++)
         c[i] = nir_imm_float(b, i < 3 && (*mark & (1u << i)) ? 1.0e4f : 0.0f);
      if (v->num_components > 1) {
         repl = nir_vec(b, c, v->num_components);
      } else {
         /* DXVK stores outputs one component at a time through a vector
          * element deref with a constant index. */
         unsigned comp = 0;
         if (deref->deref_type == nir_deref_type_array &&
             glsl_type_is_vector(nir_deref_instr_parent(deref)->type) &&
             nir_src_is_const(deref->arr.index))
            comp = MIN2(nir_src_as_uint(deref->arr.index), 3);
         repl = c[comp];
      }
   }
   nir_def *nv = nir_bcsel(b, ok, v, repl);
   nir_src_rewrite(&intr->src[1], nv);
   return true;
}

static bool
panvk_nanscrub_match(const char *spec, const blake3_hash h)
{
   if (!strcmp(spec, "all"))
      return true;
   char hex[BLAKE3_HEX_LEN];
   _mesa_blake3_format(hex, h);
   bool neg = spec[0] == '!';
   if (neg)
      spec++;
   bool hit = false;
   for (const char *t = spec; *t && !hit;) {
      size_t n = strcspn(t, ",");
      unsigned lo, hi;
      char tok[BLAKE3_HEX_LEN];
      snprintf(tok, sizeof(tok), "%.*s", (int)MIN2(n, sizeof(tok) - 1), t);
      if (sscanf(tok, "%x-%x", &lo, &hi) == 2 && strchr(tok, '-'))
         hit = h[0] >= lo && h[0] <= hi;
      else
         hit = n && !strncmp(hex, tok, strlen(tok));
      t += n + (t[n] == ',');
   }
   return hit != neg;
}

static void
panvk_nanscrub(nir_shader *nir)
{
   /* Spec: "all", or a comma list of tokens, each LO-HI (first hash byte, hex)
    * or a hex prefix of the blake3; a leading '!' inverts the match.
    * "mark:SHIFT": every FS, marker colour from (hash byte 0 >> SHIFT) & 7. */
   const char *spec = getenv("VALK_NANSCRUB");
   if (!spec || nir->info.stage != MESA_SHADER_FRAGMENT || nir->info.internal)
      return;
   unsigned shift;
   if (sscanf(spec, "mark:%u", &shift) == 1) {
      uint32_t mark = (nir->info.source_blake3[0] >> shift) & 7;
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, panvk_nanscrub_store,
               nir_metadata_control_flow, &mark);
      return;
   }
   if (!panvk_nanscrub_match(spec, nir->info.source_blake3))
      return;
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, panvk_nanscrub_store,
            nir_metadata_control_flow, NULL);
}

static void
panvk_preprocess_nir(struct vk_physical_device *vk_pdev,
                     nir_shader *nir,
                     UNUSED const struct vk_pipeline_robustness_state *rs)
{
   struct panvk_physical_device *pdev = to_panvk_physical_device(vk_pdev);

   panvk_nanscrub(nir);
   NIR_PASS(_, nir, panvk_lower_const_store_runs);

   /* Lower mediump temporary vars before NIR has the chance to screw it up
    * and delete the mediump information.  On the old back-end, this might be
    * a performance regression because of all the extra f2f it may insert but
    * Kraid is good enough at fusing float conversions into other ALU ops that
    * it doesn't really matter.
    */
   if (pan_use_kraid(PAN_ARCH, nir->info.stage, nir->info.internal)) {
      NIR_PASS(_, nir, nir_lower_mediump_vars,
               nir_var_shader_temp | nir_var_function_temp);
   }

   /* Ensure to regroup output variables at the same location */
   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, nir_opt_vectorize_io_vars, nir_var_shader_out);

#if PAN_ARCH < 9
   /* This needs to be done before lower_io_vars_to_temporaries, because we
    * generate additional writes to gl_Position and we want those to be
    * collected into one by lower_io_vars_to_temporaries.
    */
   NIR_PASS(_, nir, lower_layer_writes);
#endif

   NIR_PASS(_, nir, nir_lower_io_vars_to_temporaries,
            nir_shader_get_entrypoint(nir), nir_var_shader_out);

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);

   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_combine_stores, nir_var_all);
   NIR_PASS(_, nir, nir_opt_loop);

   NIR_PASS(_, nir, nir_opt_barrier_modes);
   NIR_PASS(_, nir, nir_opt_acquire_release_barriers, SCOPE_DEVICE);

   /* Do texture lowering here. We need to lower texture stuff
    * now, before we call panvk_per_arch(nir_lower_descriptors)() because some
    * of the texture lowering generates nir_texop_txs which we handle as part
    * of descriptor lowering.
    *
    * TODO: We really should be doing this in common code, not duplicated in
    * panvk. In order to do that, we need to rework the panfrost compile
    * flow to look more like the Intel flow:
    *
    *  1. Compile SPIR-V to NIR and maybe do a tiny bit of lowering that needs
    *     to be done really early.
    *
    *  2. pan_preprocess_nir: Does common lowering and runs the optimization
    *     loop.  Nothing here should be API-specific.
    *
    *  3. Do additional lowering in panvk
    *
    *  4. pan_postprocess_nir: Does final lowering and runs the optimization
    *     loop again.  This can happen as part of the final compile.
    *
    * This would give us a better place to do panvk-specific lowering.
    */
   NIR_PASS(_, nir, nir_lower_system_values);

#if PAN_ARCH == 9
   /* The v9 compiler options say instance_id includes the base instance
    * (the hardware adds the PRIMITIVE instance offset to it), so
    * nir_lower_system_values() turned InstanceIndex into a bare
    * load_instance_id. The JM backend keeps the hardware instance offset at
    * zero, because Mali applies it before the instance divisor, so add
    * firstInstance back from the sysval here.
    */
   if (nir->info.stage == MESA_SHADER_VERTEX)
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, panvk_add_base_instance,
               nir_metadata_control_flow, NULL);
#endif

   nir_lower_compute_system_values_options options = {
      .has_base_workgroup_id = true,
      .shuffle_local_ids_for_quad_derivatives = true,
   };

   NIR_PASS(_, nir, nir_lower_compute_system_values, &options);

   if (nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, nir_lower_wpos_center);

   assert(pdev->kmod.dev->props.shader_present != 0);
   uint64_t core_max_id =
      util_last_bit(pdev->kmod.dev->props.shader_present) - 1;
   NIR_PASS(_, nir, nir_inline_sysval, nir_intrinsic_load_core_max_id_arm,
            core_max_id);

   pan_preprocess_nir(nir, PAN_ARCH);
}

/* LOCAL (Valkyrie, RP4-90): a VS of a pipeline that draws polygons as
 * lines or points also gets the SW variant, for the polygon mode
 * passthrough GS (fillModeNonSolid). */
static bool
panvk_vs_needs_polymode_gs(const struct vk_device *dev,
                           const struct vk_graphics_pipeline_state *state)
{
   return dev->enabled_features.fillModeNonSolid && state && state->rs &&
          state->rs->polygon_mode != VK_POLYGON_MODE_FILL;
}

static void
panvk_hash_state(struct vk_physical_device *device,
                 const struct vk_graphics_pipeline_state *state,
                 const struct vk_features *enabled_features,
                 VkShaderStageFlags stages, blake3_hash blake3_out)
{
   struct mesa_blake3 blake3_ctx;
   _mesa_blake3_init(&blake3_ctx);

   if (state != NULL) {
      /* This doesn't impact the shader compile but it does go in the
       * panvk_shader and gets [de]serialized along with the binary so
       * we need to hash it.
       */
      bool sample_shading_enable =
         state->ms && state->ms->sample_shading_enable;
      _mesa_blake3_update(&blake3_ctx, &sample_shading_enable,
                          sizeof(sample_shading_enable));

      _mesa_blake3_update(&blake3_ctx, &state->mv->view_mask,
                          sizeof(state->mv->view_mask));

      if (state->ial)
         _mesa_blake3_update(&blake3_ctx, state->ial, sizeof(*state->ial));

      /* LOCAL (Valkyrie, RP4-90): only hashed when set, so other pipelines
       * keep their hashes. */
      if ((stages & VK_SHADER_STAGE_VERTEX_BIT) &&
          enabled_features->fillModeNonSolid && state->rs &&
          state->rs->polygon_mode != VK_POLYGON_MODE_FILL) {
         const uint8_t polymode = state->rs->polygon_mode;
         _mesa_blake3_update(&blake3_ctx, &polymode, sizeof(polymode));
      }
   }

#if PAN_ARCH == 9
   /* LOCAL (Valkyrie, RP4-90): PANVK_DEBUG=dxvk and the clip/cull features
    * change the compiled code (FS clip/cull tests, clip/cull IO split,
    * cull indicators). Without them in the key, a binary compiled with the
    * switch off, or on a device without the feature, came back from the
    * disk cache with them on (fast-linked FS libraries: 8 XFB stream
    * clip/cull dEQP fails after a switch-off run) and the reverse. Only
    * hashed with the switch on: the default path keeps its keys. */
   if (PANVK_DEBUG(DXVK)) {
      /* fillModeNonSolid: the VS SW variant (see also the polygon mode
       * hashed above); multiViewport: the GS rasterization variant's
       * viewport select (panvk_lower_gs_viewport_select()). */
      const uint8_t dxvk_key[5] = {
         1,
         enabled_features && enabled_features->shaderClipDistance,
         enabled_features && enabled_features->shaderCullDistance,
         enabled_features && enabled_features->fillModeNonSolid,
         enabled_features && enabled_features->multiViewport,
      };
      _mesa_blake3_update(&blake3_ctx, dxvk_key, sizeof(dxvk_key));
   }
#endif

   _mesa_blake3_final(&blake3_ctx, blake3_out);
}

#if PAN_ARCH >= 9
static bool
valhall_pack_buf_idx(nir_builder *b, nir_instr *instr, UNUSED void *data)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
   unsigned index_src;

   switch (intrin->intrinsic) {
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
      index_src = 0;
      break;

   case nir_intrinsic_store_ssbo:
      index_src = 1;
      break;

   default:
      return false;
   }

   nir_def *index = intrin->src[index_src].ssa;

   /* The descriptor lowering pass can add UBO loads, and those already have the
    * right index format. */
   if (index->num_components == 1)
      return false;

   b->cursor = nir_before_instr(&intrin->instr);

   /* The valhall backend expects nir_address_format_32bit_index_offset,
    * but address mode is nir_address_format_vec2_index_32bit_offset to allow
    * us to store the array size, set and index without losing information
    * while walking the descriptor deref chain (needed to do a bound check on
    * the array index when we reach the end of the chain).
    * Turn it back to nir_address_format_32bit_index_offset after IOs
    * have been lowered. */
   nir_def *packed_index =
      nir_iadd(b, nir_channel(b, index, 0), nir_channel(b, index, 1));
   nir_src_rewrite(&intrin->src[index_src], packed_index);
   return true;
}
#endif

static bool
is_robust_ssbo_intr(const nir_intrinsic_instr *intr, UNUSED const void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
      return true;
   default:
      return false;
   }
}

#if PAN_ARCH == 9
/* LOCAL (Valkyrie, RP4-90): robustBufferAccess2 for storage texel buffers
 * under PANVK_DEBUG=dxvk: v9 image accesses past the buffer view are not
 * dropped/zeroed by the hardware, so bounds-check them in the shader. */
static bool
is_robust_texel_buf_intr(const nir_intrinsic_instr *intr,
                         UNUSED const void *data)
{
   switch (intr->intrinsic) {
   /* Loads: panvk_v9_lower_robust_texel_loads (format-aware OOB value). */
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
      return nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_BUF;
   default:
      return false;
   }
}
#endif

#if PAN_ARCH == 9
/* LOCAL (Valkyrie, RP4-90): robustBufferAccess2 / nullDescriptor reads of
 * texel buffers under PANVK_DEBUG=dxvk. v9 texel buffer reads are LEA_BUF +
 * LD_CVT with the conversion kept in dword 7 of the BUFFER descriptor; nothing
 * bounds them. Vulkan wants an out-of-range texel to read as zero with the
 * format's missing components filled in, i.e. (0,0,0,1) when the format has
 * no alpha and (0,0,0,0) when it has. The shader does not know the format
 * (uniform texel buffers, storage texel buffers without a format qualifier),
 * so CreateBufferView / GetDescriptorEXT put a second conversion in dword 6:
 * CONSTANT with 0001 or 0000. Out of range, the read goes to element 0 with
 * that conversion (a CONSTANT format reads no memory; element 0 keeps the
 * address inside the view anyway). A null descriptor has 0 in both dwords,
 * which pan_nir_load_va_buf_cvt already maps to CONSTANT 0000.
 * Runs after descriptor lowering (handles are resource-table handles). */
static nir_def *
panvk_v9_robust_texel_addr_cvt(nir_builder *b, nir_def *handle, nir_def *idx,
                               nir_def **cvt_out)
{
   nir_def *size = pan_nir_load_va_desc(b, 1, 32, handle, 1 * 4);
   nir_def *stride = pan_nir_load_va_desc(b, 1, 32, handle, 4 * 4);
   /* idx < 2^28 keeps idx * stride + stride (stride <= 16) inside 32 bits;
    * a larger index is past any 32-bit size anyway. Negative = huge. */
   nir_def *end = nir_iadd(b, nir_imul(b, idx, stride), stride);
   nir_def *in = nir_iand(b, nir_ult_imm(b, idx, 1u << 28), nir_uge(b, size, end));
   in = nir_iand(b, in, nir_ine_imm(b, stride, 0));

   nir_def *oob_cvt = pan_nir_load_va_desc(b, 1, 32, handle, 6 * 4);
   nir_def *zero_cvt = nir_imm_int(b, MALI_CONSTANT << 12 |
                                         MALI_RGB_COMPONENT_ORDER_0000);
   oob_cvt = nir_bcsel(b, nir_ieq_imm(b, oob_cvt, 0), zero_cvt, oob_cvt);
   *cvt_out = nir_bcsel(b, in, pan_nir_load_va_buf_cvt(b, handle), oob_cvt);

   nir_def *eff_idx = nir_bcsel(b, in, idx, nir_imm_int(b, 0));
   return nir_pack_64_2x32(b, nir_lea_buf_pan(b, handle, eff_idx));
}

struct panvk_robust_texel_ctx {
   bool storage, uniform;
};

static bool
panvk_v9_lower_robust_texel_load(nir_builder *b, nir_instr *instr, void *data)
{
   const struct panvk_robust_texel_ctx *ctx = data;

   if (instr->type == nir_instr_type_intrinsic) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      if (!ctx->storage || intr->intrinsic != nir_intrinsic_image_load ||
          nir_intrinsic_image_dim(intr) != GLSL_SAMPLER_DIM_BUF)
         return false;

      b->cursor = nir_before_instr(instr);
      nir_def *cvt;
      nir_def *addr = panvk_v9_robust_texel_addr_cvt(
         b, intr->src[0].ssa, nir_channel(b, intr->src[1].ssa, 0), &cvt);
      nir_def *val = nir_load_global_cvt_pan(
         b, intr->def.num_components, intr->def.bit_size, addr, cvt,
         .dest_type = nir_intrinsic_dest_type(intr));
      nir_def_replace(&intr->def, val);
      return true;
   }

   if (instr->type == nir_instr_type_tex) {
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      if (!ctx->uniform || tex->op != nir_texop_txf ||
          tex->sampler_dim != GLSL_SAMPLER_DIM_BUF)
         return false;

      int h = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
      int c = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      if (h < 0 || c < 0)
         return false;

      b->cursor = nir_before_instr(instr);
      nir_def *cvt;
      nir_def *addr = panvk_v9_robust_texel_addr_cvt(
         b, tex->src[h].src.ssa, nir_channel(b, tex->src[c].src.ssa, 0), &cvt);
      nir_def *val = nir_load_global_cvt_pan(b, tex->def.num_components,
                                             tex->def.bit_size, addr, cvt,
                                             .dest_type = tex->dest_type);
      nir_def_replace(&tex->def, val);
      return true;
   }

   return false;
}
#endif

static bool
valhall_lower_get_ssbo_size(struct nir_builder *b,
                            nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_get_ssbo_size)
      return false;

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *res_handle = nir_channel(b, intr->src[0].ssa, 0);
   nir_def *table_idx = nir_ushr_imm(b, res_handle, 24);
   nir_def *res_idx = nir_iand_imm(b, res_handle, BITFIELD_MASK(24));
   nir_def *res_table = nir_ior_imm(b, table_idx, pan_res_handle(62, 0));
   nir_def *buf_idx = nir_iadd(b, res_idx, nir_channel(b, intr->src[0].ssa, 1));
   nir_def *desc_offset = nir_imul_imm(b, buf_idx, PANVK_DESCRIPTOR_SIZE);
   nir_def *size = nir_load_ubo(
      b, 1, 32, res_table, nir_iadd_imm(b, desc_offset, 4), .range = ~0u,
      .align_mul = PANVK_DESCRIPTOR_SIZE, .align_offset = 4);

   nir_def_replace(&intr->def, size);
   return true;
}

static bool
valhall_lower_robust_store_ssbo(struct nir_builder *b,
                                nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_ssbo)
      return false;

   const VkPipelineRobustnessBufferBehaviorEXT *storage_buffers = data;

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *value = intr->src[0].ssa;
   nir_def *index = intr->src[1].ssa;
   nir_def *offset = intr->src[2].ssa;

   nir_def *size = nir_get_ssbo_size(b, 32, index);
   nir_def *bound = size;

   if (*storage_buffers ==
       VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT) {
      unsigned bytes = value->num_components * value->bit_size / 8;
      nir_def *valid = nir_ult(b, nir_iadd_imm(b, offset, bytes - 1), size);

      bound = nir_bcsel(b, valid, size, nir_imm_int(b, 0));
   }

   nir_def *packed_index =
      nir_iadd(b, nir_channel(b, index, 0), nir_channel(b, index, 1));
   nir_def *base =
      nir_load_ssbo_address(b, 1, 64, packed_index, nir_imm_int(b, 0));

   nir_store_global_bounded(b, value, base, offset, bound,
                            .write_mask = nir_intrinsic_write_mask(intr),
                            .access = nir_intrinsic_access(intr),
                            .align_mul = nir_intrinsic_align_mul(intr),
                            .align_offset = nir_intrinsic_align_offset(intr));

   nir_instr_remove(&intr->instr);
   return true;
}

static bool
collect_push_constant(struct nir_builder *b, nir_intrinsic_instr *intr,
                      void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_push_constant)
      return false;

   struct panvk_shader_variant *shader = data;
   uint32_t base = nir_intrinsic_base(intr);
   bool is_sysval = base >= SYSVALS_PUSH_CONST_BASE;
   uint32_t offset, size;

   if (is_sysval)
      base -= SYSVALS_PUSH_CONST_BASE;

   /* If the offset is dynamic, we need to flag [base:base+range] as used, to
    * allow global mem access. */
   if (!nir_src_is_const(intr->src[0])) {
      offset = base;
      size = nir_intrinsic_range(intr);

      /* Flag the push_uniforms sysval as needed if we have an indirect offset.
       */
      shader_use_sysval(shader, common, push_uniforms);
   } else {
      offset = base + nir_src_as_uint(intr->src[0]);
      size = (intr->def.bit_size / 8) * intr->def.num_components;
   }

   if (is_sysval)
      shader_use_sysval_range(shader, offset, size);
   else
      shader_use_push_const_range(shader, offset, size);

   return true;
}

static bool
move_push_constant(struct nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_push_constant)
      return false;

   struct panvk_shader_variant *shader = data;
   unsigned base = nir_intrinsic_base(intr);
   bool is_sysval = base >= SYSVALS_PUSH_CONST_BASE;

   if (is_sysval)
      base -= SYSVALS_PUSH_CONST_BASE;

   b->cursor = nir_before_instr(&intr->instr);

   if (nir_src_is_const(intr->src[0])) {
      unsigned offset = base + nir_src_as_uint(intr->src[0]);

      /* We place the sysvals first, and then comes the user push constants.
       * We do that so we always have the blend constants at offset 0 for
       * blend shaders. */
      if (is_sysval)
         offset = shader_remapped_sysval_offset(shader, offset);
      else
         offset = shader_remapped_push_const_offset(shader, offset);

      nir_src_rewrite(&intr->src[0], nir_imm_int(b, offset));

      /* We always set the range/base to zero, to make sure no pass is using it
       * after that point. */
      nir_intrinsic_set_base(intr, 0);
      nir_intrinsic_set_range(intr, 0);
   } else {
      /* We don't use load_sysval() on purpose, because it would set
       * .base=SYSVALS_PUSH_CONST_BASE, and we're supposed to force a base of
       * zero in this pass. */
      unsigned push_const_buf_offset = shader_remapped_sysval_offset(
         shader, sysval_offset(common, push_uniforms));
      nir_def *push_const_buf = nir_load_push_constant(
         b, 1, 64, nir_imm_int(b, push_const_buf_offset));
      unsigned push_const_offset = is_sysval ?
         shader_remapped_sysval_offset(shader, base) :
         shader_remapped_push_const_offset(shader, base);
      nir_def *offset = nir_iadd_imm(b, intr->src[0].ssa, push_const_offset);
      unsigned align = nir_combined_align(nir_intrinsic_align_mul(intr),
                                          nir_intrinsic_align_offset(intr));

      /* We assume an alignment of 64-bit max for packed push-constants. */
      align = MIN2(align, FAU_WORD_SIZE);
      nir_def *value = nir_load_global(
         b, intr->def.num_components, intr->def.bit_size,
         nir_iadd(b, push_const_buf, nir_u2u64(b, offset)), .align_mul = align);

      nir_def_replace(&intr->def, value);
   }

   return true;
}

static void
lower_load_push_consts(nir_shader *nir, struct panvk_shader_variant *shader)
{
   /* Before we lower load_push_constant()s with a dynamic offset to global
    * loads, we want to run a few optimization passes to get rid of offset
    * calculation involving only constant values. */
   bool progress = false;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_cse);

      nir_opt_peephole_select_options peephole_select_options = {
         .limit = 64,
         .expensive_alu_ok = true,
      };
      NIR_PASS(progress, nir, nir_opt_peephole_select, &peephole_select_options);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
   } while (progress);

   /* We always reserve the 4 blend constant words for fragment shaders,
    * because we don't know the blend configuration at this point, and
    * we might end up with a blend shader reading those blend constants. */
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      /* We rely on blend constants being placed first and covering 4 words. */
      STATIC_ASSERT(
         offsetof(struct panvk_graphics_sysvals, blend.constants) == 0 &&
         sizeof(((struct panvk_graphics_sysvals *)NULL)->blend.constants) ==
            16);

      shader_use_sysval(shader, graphics, blend.constants);
   }

   progress = false;
   NIR_PASS(progress, nir, nir_shader_intrinsics_pass, collect_push_constant,
            nir_metadata_all, shader);

   /* Some load_push_constant instructions might be eliminated after
    * scalarization+dead-code-elimination. Since these pass happen in
    * bifrost_compile(), we can't run the push_constant packing after the
    * optimization took place, so let's just have our own FAU count instead
    * of using info.fau.end to make it consistent with the
    * used_{sysvals,push_consts} bitmaps, even if it sometimes implies loading
    * more than we really need. Doing that also takes into account the fact
    * blend constants are never loaded from the fragment shader, but might be
    * needed in the blend shader. */
   shader->fau.sysval_count = BITSET_COUNT(shader->fau.used_sysvals);
   /* 32 FAUs (256 bytes) are reserved for API push constants */
   assert(shader->fau.sysval_count <= FAU_WORD_COUNT - 32 &&
          "too many sysval FAUs");
   shader->fau.total_count =
      shader->fau.sysval_count + BITSET_COUNT(shader->fau.used_push_consts);
   assert(shader->fau.total_count <= FAU_WORD_COUNT &&
          "asking for more FAUs than the hardware has to offer");

   if (!progress)
      return;

   NIR_PASS(_, nir, nir_shader_intrinsics_pass, move_push_constant,
            nir_metadata_control_flow, shader);
}

struct lower_ycbcr_state {
   uint32_t set_layout_count;
   struct vk_descriptor_set_layout *const *set_layouts;
};

static const struct vk_ycbcr_conversion_state *
lookup_ycbcr_conversion(const void *_state, uint32_t set,
                        uint32_t binding, uint32_t array_index)
{
   const struct lower_ycbcr_state *state = _state;
   assert(set < state->set_layout_count);
   assert(state->set_layouts[set] != NULL);
   const struct panvk_descriptor_set_layout *set_layout =
      to_panvk_descriptor_set_layout(state->set_layouts[set]);
   assert(binding < set_layout->binding_count);

   const struct panvk_descriptor_set_binding_layout *bind_layout =
      &set_layout->bindings[binding];

   if (bind_layout->immutable_samplers == NULL)
      return NULL;

   array_index = MIN2(array_index, bind_layout->desc_count - 1);

   const struct panvk_sampler *sampler =
      bind_layout->immutable_samplers[array_index];

   if (!sampler || !sampler->vk.ycbcr_conversion)
      return NULL;

   const struct vk_ycbcr_conversion_state *conversion =
      &sampler->vk.ycbcr_conversion->state;
   if (panvk_image_use_yuv_tex(PAN_ARCH, conversion->format))
      return NULL;

   return conversion;
}

static unsigned
glsl_type_size(const struct glsl_type *type, bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

static void
panvk_lower_nir(struct panvk_device *dev, nir_shader *nir,
                uint32_t set_layout_count,
                struct vk_descriptor_set_layout *const *set_layouts,
                const struct vk_pipeline_robustness_state *rs,
                const struct vk_graphics_pipeline_state *state,
                struct panvk_shader_desc_info *desc_info)
{
   mesa_shader_stage stage = nir->info.stage;

   NIR_PASS(_, nir, nir_opt_large_constants, NULL, 32);

   /* Run before descriptor and explicit-IO lowering so the memory derefs this
    * pass emits get lowered by them.
    */
   NIR_PASS(_, nir, panvk_nir_lower_cooperative_matrix,
            pan_subgroup_size(PAN_ARCH));

   const nir_opt_access_options access_options = {
      .is_vulkan = true,
   };
   NIR_PASS(_, nir, nir_opt_access, &access_options);

   const struct lower_ycbcr_state ycbcr_state = {
      .set_layout_count = set_layout_count,
      .set_layouts = set_layouts,
   };
   NIR_PASS(_, nir, nir_vk_lower_ycbcr_tex, lookup_ycbcr_conversion,
            &ycbcr_state);

   /* We need to do this before nir_lower_descriptors so any image_deref_size
    * intrinsics generated can be lowered there.
    */
   if (PAN_ARCH < 9)
      NIR_PASS(_, nir, pan_nir_lower_image_ms);

#if PAN_ARCH == 9
   if (PANVK_DEBUG(DXVK) &&
       rs->storage_buffers ==
          VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT)
      NIR_PASS(_, nir, nir_lower_robust_access, is_robust_texel_buf_intr,
               NULL);
#endif

   panvk_per_arch(nir_lower_descriptors)(nir, dev, rs, set_layout_count,
                                         set_layouts, state, desc_info);

#if PAN_ARCH == 9
   if (PANVK_DEBUG(DXVK)) {
      const struct panvk_robust_texel_ctx rt = {
         .storage = rs->storage_buffers ==
                    VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
         .uniform = rs->uniform_buffers ==
                    VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT,
      };
      if (rt.storage || rt.uniform)
         NIR_PASS(_, nir, nir_shader_instructions_pass,
                  panvk_v9_lower_robust_texel_load, nir_metadata_none,
                  (void *)&rt);
   }
#endif

   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_memcpy);

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ubo,
            panvk_buffer_ubo_addr_format(rs->uniform_buffers));
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ssbo,
            panvk_buffer_ssbo_addr_format(rs->storage_buffers));
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
            nir_address_format_64bit_global);

   /* nir_lower_ssbo lowers SSBO writes to unbounded store_global, so the
    * descriptor-level bounds check Mali HW does for native buffer
    * loads/stores is bypassed. Insert software bounds checks here for SSBO
    * accesses when robust storage buffer access is requested.
    *
    * If the backend has store_global_bounded, stores are turned into that
    * first. The bounds check is then part of the instruction, and only
    * atomics are left for the software checks. */
   if (rs->storage_buffers != VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT) {
      if (nir->options->has_store_global_bounded)
         NIR_PASS(_, nir, nir_shader_intrinsics_pass,
                  valhall_lower_robust_store_ssbo, nir_metadata_control_flow,
                  (void *)&rs->storage_buffers);

      NIR_PASS(_, nir, nir_lower_robust_access, is_robust_ssbo_intr, NULL);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_dce);
   }

#if PAN_ARCH >= 9
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, valhall_lower_get_ssbo_size,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_shader_instructions_pass, valhall_pack_buf_idx,
            nir_metadata_control_flow, NULL);
#endif

   if (mesa_shader_stage_uses_workgroup(stage)) {
      NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
               shared_type_info);

      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
               nir_address_format_32bit_offset);
   }

   if (nir->info.zero_initialize_shared_memory && nir->info.shared_size > 0) {
      /* Align everything up to 16 bytes to take advantage of load store
       * vectorization. */
      nir->info.shared_size = align(nir->info.shared_size, 16);
      NIR_PASS(_, nir, nir_zero_initialize_shared_memory, nir->info.shared_size,
               16);

      /* We need to call lower_compute_system_values again because
       * nir_zero_initialize_shared_memory generates load_invocation_id which
       * has to be lowered to load_invocation_index.
       */
      NIR_PASS(_, nir, nir_lower_compute_system_values, NULL);
   }

   /* Needed to turn shader_temp into function_temp since the backend only
    * handles the latter for now.
    */
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   if (PANVK_DEBUG(NIR)) {
      mesa_logi("translated nir:");
      nir_log_shaderi(nir);
   }
}

static void
panvk_lower_nir_io(nir_shader *nir)
{
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_shader_in | nir_var_shader_out, UINT32_MAX);
   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
            glsl_type_size, nir_lower_io_use_interpolated_input_intrinsics);

   /* nir_lower_io just computes offsets based on the original deref and
    * lower_indirect_derefs ensures that the array derefs have a constant
    * index.  Constant-fold and copy-prop before we go into
    * poly_nir_lower_sw_vs() or poly_nir_lower_gs() so it sees actual constants.
    */
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_dce);
}

/* LOCAL (Valkyrie, RP4-90 perf): see panvk_shader_variant::fs.clip_only_discard. */
static void
panvk_fs_noclip_earlyzs(struct panvk_shader_variant *shader)
{
   struct pan_shader_info info = shader->info;
   info.fs.can_discard = false;
   info.fs.sidefx = info.writes_global;
   shader->fs.earlyzs_lut_noclip = pan_earlyzs_analyze(&info, PAN_ARCH);
   shader->fs.can_fpk_noclip =
      !info.fs.writes_depth && !info.fs.writes_stencil &&
      !info.fs.writes_coverage && !info.fs.outputs_read;
}

static VkResult
panvk_compile_nir(struct panvk_device *dev, nir_shader *nir,
                  VkShaderCreateFlagsMESA internal_flags,
                  const struct pan_compile_inputs *compile_input,
                  const struct vk_graphics_pipeline_state *state,
                  const uint32_t *noperspective_varyings,
                  struct panvk_shader_desc_info *desc_info,
                  struct panvk_shader_variant *shader)
{
   const bool dump_asm =
      internal_flags & VK_SHADER_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_MESA;

   /* We're going to modify this so make our own copy to be nicer to callers */
   struct pan_compile_inputs input = *compile_input;

   bool allow_merging_workgroups = panvk_can_merge_workgroups(nir);
   panvk_lower_non_uniform(nir, allow_merging_workgroups);

   pan_postprocess_nir(nir, &input, &shader->info);

   if (noperspective_varyings && nir->info.stage == MESA_SHADER_VERTEX) {
      NIR_PASS(_, nir, nir_inline_sysval,
               nir_intrinsic_load_noperspective_varyings_pan,
               *noperspective_varyings);
   }

   struct panvk_lower_sysvals_context lower_sysvals_ctx = {
      .shader = shader,
      .state = state,
   };

   NIR_PASS(_, nir, nir_shader_instructions_pass, panvk_lower_sysvals,
            nir_metadata_control_flow, &lower_sysvals_ctx);

   lower_load_push_consts(nir, shader);

   /* Reserve sysvals/push-const, the compiler may fill the remaining space with
    * promoted constants. */
   input.fau.reserved = shader->fau.total_count * 2;
   input.fau.promote_immediates = true;

   struct util_dynarray binary = UTIL_DYNARRAY_INIT;
   pan_shader_compile(nir, &input, &binary, &shader->info);

   /* Propagate potential additional FAU values into the panvk info struct. */
   /* FAU consts are pushed as 32bit values, but total_count is for 64bit
    * ones. */
   shader->fau.total_count = DIV_ROUND_UP(shader->info.fau.count, 2);

   void *bin_ptr = util_dynarray_element(&binary, uint8_t, 0);
   unsigned bin_size = util_dynarray_num_elements(&binary, uint8_t);

   shader->bin_size = 0;
   shader->bin_ptr = NULL;

   if (bin_size) {
      void *data = malloc(bin_size);

      if (data == NULL)
         return panvk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

      memcpy(data, bin_ptr, bin_size);
      shader->bin_size = bin_size;
      shader->bin_ptr = data;
   }
   util_dynarray_fini(&binary);

#if PAN_ARCH < 9
   if (nir->constant_data_size) {
      shader->data_ptr = mem_dup(nir->constant_data, nir->constant_data_size);

      if (shader->data_ptr == NULL)
         return panvk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

      shader->data_size = nir->constant_data_size;
   }
#endif

   if (dump_asm) {
      shader->nir_str = nir_shader_as_str(nir, NULL);

      char *data = NULL;
      size_t disasm_size = 0;

      if (shader->bin_size) {
         struct u_memstream mem;
         if (u_memstream_open(&mem, &data, &disasm_size)) {
            FILE *const stream = u_memstream_get(&mem);
            struct panvk_physical_device *phys_dev =
               to_panvk_physical_device(dev->vk.physical);
            pan_disassemble(stream, shader->bin_ptr, shader->bin_size,
                            phys_dev->kmod.dev->props.gpu_id, false);
            if (nir->constant_data_size) {
               fprintf(stream, "constant data (%u bytes):\n",
                       nir->constant_data_size);
               u_hexdump_words(stream, nir->constant_data, nir->constant_data_size);
            }
            u_memstream_close(&mem);
         }
      }

      char *asm_str = malloc(disasm_size + 1);
      memcpy(asm_str, data, disasm_size);
      asm_str[disasm_size] = '\0';
      free(data);

      shader->asm_str = asm_str;
   }

   /* Pad the total to the 64-bit-aligned FAU count; it's used to initialize the
    * RSD in pan_shader_prepare_rsd().
    */
   shader->info.fau.count = shader->fau.total_count * 2;

#if PAN_ARCH < 9
   /* Patch the descriptor count */
   shader->info.ubo_count =
      desc_info->others.count[PANVK_BIFROST_DESC_TABLE_UBO] +
      desc_info->dyn_ubos.count;
   shader->info.texture_count =
      desc_info->others.count[PANVK_BIFROST_DESC_TABLE_TEXTURE];
   shader->info.sampler_count =
      desc_info->others.count[PANVK_BIFROST_DESC_TABLE_SAMPLER];

   /* Dummy sampler. */
   if (!shader->info.sampler_count && shader->info.texture_count)
      shader->info.sampler_count++;

   if (nir->info.stage == MESA_SHADER_VERTEX) {
      /* We leave holes in the attribute locations, but pan_shader.c assumes the
       * opposite. Patch attribute_count accordingly, so
       * pan_shader_prepare_rsd() does what we expect.
       */
      uint32_t gen_attribs =
         (shader->info.attributes_read & VERT_BIT_GENERIC_ALL) >>
         VERT_ATTRIB_GENERIC0;

      shader->info.attribute_count = util_last_bit(gen_attribs);

      /* NULL IDVS shaders are not allowed. */
      if (!bin_size)
         shader->info.vs.idvs = false;
   }

   /* Image attributes start at MAX_VS_ATTRIBS in the VS attribute table,
    * and zero in other stages.
    */
   if (desc_info->others.count[PANVK_BIFROST_DESC_TABLE_IMG] > 0)
      shader->info.attribute_count =
         desc_info->others.count[PANVK_BIFROST_DESC_TABLE_IMG] +
         (nir->info.stage == MESA_SHADER_VERTEX ? MAX_VS_ATTRIBS : 0);
#endif

   switch (nir->info.stage) {
   case MESA_SHADER_COMPUTE:
   case MESA_SHADER_KERNEL:
      shader->cs.local_size.x = nir->info.workgroup_size[0];
      shader->cs.local_size.y = nir->info.workgroup_size[1];
      shader->cs.local_size.z = nir->info.workgroup_size[2];
      shader->info.cs.allow_merging_workgroups = allow_merging_workgroups;
      break;

   case MESA_SHADER_FRAGMENT:
      shader->fs.earlyzs_lut = pan_earlyzs_analyze(&shader->info, PAN_ARCH);
      panvk_fs_noclip_earlyzs(shader);
      break;

   default:
      break;
   }

   return VK_SUCCESS;
}

#if PAN_ARCH >= 9
static enum mali_flush_to_zero_mode
shader_ftz_mode(struct panvk_shader_variant *shader)
{
   if (shader->info.ftz_fp32) {
      if (shader->info.ftz_fp16)
         return MALI_FLUSH_TO_ZERO_MODE_ALWAYS;
      else
         return MALI_FLUSH_TO_ZERO_MODE_DX11;
   } else {
      /* We don't have a "flush FP16, preserve FP32" mode, but APIs
       * should not be able to generate that.
       */
      assert(!shader->info.ftz_fp16 && !shader->info.ftz_fp32);
      return MALI_FLUSH_TO_ZERO_MODE_PRESERVE_SUBNORMALS;
   }
}
#endif

static VkResult
panvk_shader_upload(struct panvk_device *dev,
                    struct panvk_shader_variant *shader,
                    const VkAllocationCallbacks *pAllocator)
{
   shader->code_mem = (struct panvk_priv_mem){0};

#if PAN_ARCH < 9
   shader->data_mem = (struct panvk_priv_mem){0};
   shader->rsd = (struct panvk_priv_mem){0};
#else
   shader->spd = (struct panvk_priv_mem){0};
#endif

   if (!shader->bin_size)
      return VK_SUCCESS;

   shader->code_mem = panvk_pool_upload_aligned(
      &dev->mempools.exec, shader->bin_ptr, shader->bin_size, 128);
   if (!panvk_priv_mem_check_alloc(shader->code_mem))
      return panvk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);

#if PAN_ARCH >= 9
   /* The inline constant pool is addressed as PC plus a 32-bit offset */
   ASSERTED uint64_t code_dev_addr = panvk_priv_mem_dev_addr(shader->code_mem);
   assert(code_dev_addr >> 32 == (code_dev_addr + shader->bin_size - 1) >> 32);
#endif

#if PAN_ARCH < 9
   if (shader->data_size) {
      shader->data_mem = panvk_pool_upload_aligned(
         &dev->mempools.rw, shader->data_ptr, shader->data_size, 64);
      if (!panvk_priv_mem_check_alloc(shader->data_mem))
         return panvk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }

   if (shader->info.stage == MESA_SHADER_FRAGMENT)
      return VK_SUCCESS;

   shader->rsd = panvk_pool_alloc_desc(&dev->mempools.rw, RENDERER_STATE);
   if (!panvk_priv_mem_check_alloc(shader->rsd))
      return panvk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);

   panvk_priv_mem_write_desc(shader->rsd, 0, RENDERER_STATE, cfg) {
      pan_shader_prepare_rsd(&shader->info,
                             panvk_shader_variant_get_dev_addr(shader), &cfg);
   }
#else
   if (shader->info.stage != MESA_SHADER_VERTEX) {
      shader->spd = panvk_pool_alloc_desc(&dev->mempools.rw, SHADER_PROGRAM);
      if (!panvk_priv_mem_check_alloc(shader->spd))
         return panvk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);

      panvk_priv_mem_write_desc(shader->spd, 0, SHADER_PROGRAM, cfg) {
         cfg.stage = pan_shader_stage(&shader->info);

         if (cfg.stage == MALI_SHADER_STAGE_FRAGMENT)
            cfg.fragment_coverage_bitmask_type = MALI_COVERAGE_BITMASK_TYPE_GL;
#if PAN_ARCH < 12
         else if (cfg.stage == MALI_SHADER_STAGE_VERTEX)
            cfg.vertex_warp_limit = MALI_WARP_LIMIT_HALF;
#endif

         cfg.register_allocation =
            pan_register_allocation(shader->info.work_reg_count);
         cfg.binary = panvk_shader_variant_get_dev_addr(shader);
         cfg.preload.r48_r63 = (shader->info.preload >> 48);
         cfg.flush_to_zero_mode = shader_ftz_mode(shader);

         if (cfg.stage == MALI_SHADER_STAGE_FRAGMENT)
            cfg.requires_helper_threads = shader->info.contains_barrier;
      }
   } else {
#if PAN_ARCH >= 12
      shader->spds.all_points =
         panvk_pool_alloc_desc(&dev->mempools.rw, SHADER_PROGRAM);
      if (!panvk_priv_mem_check_alloc(shader->spds.all_points))
         return panvk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);

      panvk_priv_mem_write_desc(shader->spds.all_points, 0, SHADER_PROGRAM,
                                cfg) {
         cfg.stage = pan_shader_stage(&shader->info);
         cfg.register_allocation =
            pan_register_allocation(shader->info.work_reg_count);
         cfg.binary = panvk_shader_variant_get_dev_addr(shader);
         cfg.preload.r48_r63 = (shader->info.preload >> 48);
         cfg.flush_to_zero_mode = shader_ftz_mode(shader);
      }

      shader->spds.all_triangles =
         panvk_pool_alloc_desc(&dev->mempools.rw, SHADER_PROGRAM);
      if (!panvk_priv_mem_check_alloc(shader->spds.all_triangles))
         return panvk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);

      panvk_priv_mem_write_desc(shader->spds.all_triangles, 0, SHADER_PROGRAM,
                                cfg) {
         cfg.stage = pan_shader_stage(&shader->info);
         cfg.register_allocation =
            pan_register_allocation(shader->info.work_reg_count);
         cfg.binary = panvk_shader_variant_get_dev_addr(shader) +
                      shader->info.vs.no_psiz_offset;
         cfg.preload.r48_r63 = (shader->info.preload >> 48);
         cfg.flush_to_zero_mode = shader_ftz_mode(shader);
      }
#else
      shader->spds.pos_points =
         panvk_pool_alloc_desc(&dev->mempools.rw, SHADER_PROGRAM);
      if (!panvk_priv_mem_check_alloc(shader->spds.pos_points))
         return panvk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);

      panvk_priv_mem_write_desc(shader->spds.pos_points, 0, SHADER_PROGRAM,
                                cfg) {
         cfg.stage = pan_shader_stage(&shader->info);
         cfg.vertex_warp_limit = MALI_WARP_LIMIT_HALF;
         cfg.register_allocation =
            pan_register_allocation(shader->info.work_reg_count);
         cfg.binary = panvk_shader_variant_get_dev_addr(shader);
         cfg.preload.r48_r63 = (shader->info.preload >> 48);
         cfg.flush_to_zero_mode = shader_ftz_mode(shader);
      }

      shader->spds.pos_triangles =
         panvk_pool_alloc_desc(&dev->mempools.rw, SHADER_PROGRAM);
      if (!panvk_priv_mem_check_alloc(shader->spds.pos_triangles))
         return panvk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);

      panvk_priv_mem_write_desc(shader->spds.pos_triangles, 0, SHADER_PROGRAM,
                                cfg) {
         cfg.stage = pan_shader_stage(&shader->info);
         cfg.vertex_warp_limit = MALI_WARP_LIMIT_HALF;
         cfg.register_allocation =
            pan_register_allocation(shader->info.work_reg_count);
         cfg.binary = panvk_shader_variant_get_dev_addr(shader) +
                      shader->info.vs.no_psiz_offset;
         cfg.preload.r48_r63 = (shader->info.preload >> 48);
         cfg.flush_to_zero_mode = shader_ftz_mode(shader);
      }

      if (shader->info.vs.secondary_enable) {
         shader->spds.var =
            panvk_pool_alloc_desc(&dev->mempools.rw, SHADER_PROGRAM);
         if (!panvk_priv_mem_check_alloc(shader->spds.var))
            return panvk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);

         panvk_priv_mem_write_desc(shader->spds.var, 0, SHADER_PROGRAM, cfg) {
            unsigned work_count = shader->info.vs.secondary_work_reg_count;

            cfg.stage = pan_shader_stage(&shader->info);
            cfg.vertex_warp_limit = MALI_WARP_LIMIT_FULL;
            cfg.register_allocation = pan_register_allocation(work_count);
            cfg.binary = panvk_shader_variant_get_dev_addr(shader) +
                         shader->info.vs.secondary_offset;
            cfg.preload.r48_r63 = (shader->info.vs.secondary_preload >> 48);
            cfg.flush_to_zero_mode = shader_ftz_mode(shader);
         }
      }
#endif
   }
#endif

   return VK_SUCCESS;
}

static void
panvk_shader_variant_destroy(struct panvk_shader_variant *shader)
{
   free((void *)shader->asm_str);
   ralloc_free((void *)shader->nir_str);

   panvk_pool_free_mem(&shader->code_mem);

#if PAN_ARCH < 9
   panvk_pool_free_mem(&shader->data_mem);
   panvk_pool_free_mem(&shader->rsd);
#else
   if (shader->info.stage != MESA_SHADER_VERTEX) {
      panvk_pool_free_mem(&shader->spd);
   } else {
#if PAN_ARCH >= 12
      panvk_pool_free_mem(&shader->spds.all_points);
      panvk_pool_free_mem(&shader->spds.all_triangles);
#else
      panvk_pool_free_mem(&shader->spds.var);
      panvk_pool_free_mem(&shader->spds.pos_points);
      panvk_pool_free_mem(&shader->spds.pos_triangles);
#endif
   }
#endif

#if PAN_ARCH < 9
   free((void *)shader->data_ptr);
#endif

   if (shader->own_bin)
      free((void *)shader->bin_ptr);
}

static void
panvk_shader_destroy(struct vk_device *vk_dev, struct vk_shader *vk_shader,
                     const VkAllocationCallbacks *pAllocator)
{
   struct panvk_shader *shader =
      container_of(vk_shader, struct panvk_shader, vk);

   panvk_shader_foreach_variant(shader, variant) {
      panvk_shader_variant_destroy(variant);
   }

#if PAN_ARCH < 9
   panvk_pool_free_mem(&shader->desc_info.others.map);
#endif

   /* LOCAL (Valkyrie, RP4-71) */
   for (unsigned p = 0; p < ARRAY_SIZE(shader->xfb.passthrough); p++) {
      if (shader->xfb.passthrough[p])
         panvk_shader_destroy(vk_dev, &shader->xfb.passthrough[p]->vk,
                              &vk_dev->alloc);
   }
   for (unsigned m = 0; m < 2; m++) {
      for (unsigned c = 0; c < 4; c++) {
         if (shader->xfb.polymode[m][c])
            panvk_shader_destroy(vk_dev, &shader->xfb.polymode[m][c]->vk,
                                 &vk_dev->alloc);
      }
   }
   free(shader->xfb.info);

   vk_shader_free(vk_dev, pAllocator, &shader->vk);
}

static const struct vk_shader_ops panvk_shader_ops;

static void
panvk_nir_make_compute_shader(nir_shader *nir)
{
   if (nir == NULL)
      return;

   nir->info.stage = MESA_SHADER_COMPUTE;
   nir->info.workgroup_size[0] = 1;
   nir->info.workgroup_size[1] = 1;
   nir->info.workgroup_size[2] = 1;
   memset(&nir->info.cs, 0, sizeof(nir->info.cs));

   nir->xfb_info = NULL;
}

static bool
lower_compute_vs_id_intrin(struct nir_builder *b,
                           nir_intrinsic_instr *intr, void *data)
{
   nir_def *global_id;
   switch (intr->intrinsic) {
   case nir_intrinsic_load_vertex_id_zero_base:
      b->cursor = nir_before_instr(&intr->instr);
      global_id = nir_load_global_invocation_id(b, 32);
      nir_def_replace(&intr->def, nir_channel(b, global_id, 0));
      return true;

   case nir_intrinsic_load_instance_id:
      b->cursor = nir_before_instr(&intr->instr);
      global_id = nir_load_global_invocation_id(b, 32);
      nir_def_replace(&intr->def, nir_channel(b, global_id, 1));
      return true;

   default:
      return false;
   }
}

static void
panvk_nir_lower_compute_vs(nir_shader *nir)
{
   /* We need to lower VS inputs now, before we call the libpoly passes so
    * that they're already tied into gl_VertexID as needed.  There's no need
    * to worry about double-lowering inputs here because this shader will be
    * treated as a compute shader by panvk_compile_nir() and it won't lower
    * any I/O for us.
    */
   pan_nir_lower_vs_inputs(nir);

   /* pan_nir_lower_vs_inputs() produces a LOT of load_vertex_id intrinsics
    * which will become control-flow.
    */
   NIR_PASS(_, nir, nir_opt_cse);

   NIR_PASS(_, nir, poly_nir_lower_sw_vs);
   NIR_PASS(_, nir, poly_nir_lower_vs_before_gs);
   NIR_PASS(_, nir, poly_nir_lower_sysvals);

   panvk_nir_make_compute_shader(nir);

   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_compute_vs_id_intrin,
            nir_metadata_control_flow, NULL);
}

/* LOCAL (Valkyrie, RP4-71): make the outputs of a GS rasterization shader
 * follow the varying layout of a vertex shader (the XFB passthrough GS takes
 * the VS's place in front of an FS compiled against that layout): base =
 * slot index of the location, value converted to the slot's bit size and
 * trimmed to its components, outputs the VS did not have dropped. */
static bool
remap_output_to_layout(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct pan_varying_layout *layout = data;

   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   const struct pan_varying_slot *slot = NULL;
   unsigned idx;
   for (idx = 0; idx < layout->count; idx++) {
      slot = pan_varying_layout_slot_at(layout, idx);
      if (slot && slot->location == sem.location)
         break;
      slot = NULL;
   }

   const unsigned comp = nir_intrinsic_component(intr);
   if (!slot || comp >= slot->ncomps) {
      /* LOCAL (Valkyrie, RP4-90): a point size the layout has no slot for
       * (libpoly's default for point output, e.g. the polygon-mode POINT
       * passthrough GS) is dropped; the draw then uses the fixed size.
       * Leaving PSIZ in outputs_written makes the compiler look for the
       * removed write (NULL dereference in bi_compile_variant). */
      if (sem.location == VARYING_SLOT_PSIZ)
         b->shader->info.outputs_written &= ~VARYING_BIT_PSIZ;
      nir_instr_remove(&intr->instr);
      return true;
   }

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *v = intr->src[0].ssa;
   unsigned wrmask = nir_intrinsic_write_mask(intr);
   if (comp + v->num_components > slot->ncomps) {
      v = nir_trim_vector(b, v, slot->ncomps - comp);
      wrmask &= BITFIELD_MASK(v->num_components);
   }

   const unsigned bits = nir_alu_type_get_type_size(slot->alu_type);
   if (bits != v->bit_size) {
      if (nir_alu_type_get_base_type(slot->alu_type) == nir_type_float)
         v = nir_f2fN(b, v, bits);
      else
         v = nir_u2uN(b, v, bits);
   }

   nir_src_rewrite(&intr->src[0], v);
   nir_intrinsic_set_base(intr, idx);
   nir_intrinsic_set_src_type(intr, slot->alu_type);
   nir_intrinsic_set_write_mask(intr, wrmask);
   return true;
}

static bool
panvk_nir_remap_outputs_to_layout(nir_shader *nir,
                                  const struct pan_varying_layout *layout)
{
   return nir_shader_intrinsics_pass(nir, remap_output_to_layout,
                                     nir_metadata_control_flow,
                                     (void *)layout);
}

#if PAN_ARCH == 9
/* LOCAL (Valkyrie, RP4-90): multiViewport. Mali has one viewport/scissor per
 * draw, so the rasterization draw of a GS writing gl_ViewportIndex is issued
 * once per viewport with that viewport's transform and scissor
 * (jm_rast_viewports()). In each copy, vertices whose viewport index is not
 * the copy's (sysval vs.vp_plus1 - 1; 0 = keep all) are moved to one point
 * outside the viewport, so their primitives draw nothing. The position is
 * written once at the end, after both outputs are known. */
static void
panvk_lower_gs_viewport_select(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   NIR_PASS(_, nir, nir_lower_returns);

   nir_variable *pos_var =
      nir_local_variable_create(impl, glsl_vec4_type(), "vps_pos");
   nir_variable *vpi_var =
      nir_local_variable_create(impl, glsl_uint_type(), "vps_vpi");
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_store_var(&b, vpi_var, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, pos_var, nir_imm_vec4(&b, 0, 0, 0, 1), 0xf);

   bool found_pos = false;
   unsigned pos_base = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_output)
            continue;
         const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
         b.cursor = nir_before_instr(instr);
         if (sem.location == VARYING_SLOT_VIEWPORT) {
            nir_def *v = nir_channel(&b, intr->src[0].ssa, 0);
            nir_store_var(&b, vpi_var, nir_u2u32(&b, v), 1);
         } else if (sem.location == VARYING_SLOT_POS) {
            const unsigned c = nir_intrinsic_component(intr);
            const unsigned mask = nir_intrinsic_write_mask(intr) << c;
            nir_def *v = intr->src[0].ssa;
            nir_def *full[4];
            for (unsigned i = 0; i < 4; i++) {
               full[i] = (i >= c && i < c + v->num_components)
                            ? nir_channel(&b, v, i - c)
                            : nir_undef(&b, 1, 32);
            }
            nir_store_var(&b, pos_var, nir_vec(&b, full, 4), mask);
            pos_base = nir_intrinsic_base(intr);
            nir_instr_remove(instr);
            found_pos = true;
         }
      }
   }
   if (!found_pos) {
      nir_progress(true, impl, nir_metadata_none);
      return;
   }

   b.cursor = nir_after_impl(impl);
   nir_def *pos = nir_load_var(&b, pos_var);
   nir_def *vpi = nir_load_var(&b, vpi_var);
   nir_def *sel = load_sysval(&b, graphics, 32, vs.vp_plus1);
   nir_def *drop = nir_iand(&b, nir_ine_imm(&b, sel, 0),
                            nir_ine(&b, vpi, nir_iadd_imm(&b, sel, -1)));
   /* NDC (2, 2): outside the viewport and so outside its scissor. */
   pos = nir_bcsel(&b, drop, nir_imm_vec4(&b, 2.0, 2.0, 0.5, 1.0), pos);
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .base = pos_base,
                    .io_semantics.location = VARYING_SLOT_POS,
                    .io_semantics.num_slots = 1,
                    .src_type = nir_type_float32);
   nir_progress(true, impl, nir_metadata_none);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
}

/* LOCAL (Valkyrie, RP4-90): shaderCullDistance (PANVK_DEBUG=dxvk) without
 * culling hardware, after Asahi's agx_nir_lower_cull_distance.c. The last
 * pre-rasterization shader (HW VS, GS rasterization variant) keeps writing the
 * cull distances (the FS may read them) and also writes, per cull distance,
 * the indicator (distance < 0 ? 1.0 : 0.0) in the BOUNDING_BOX0/1 slots
 * (padded to whole vec4s with 0.0). A primitive is culled iff some indicator
 * is 1 at all of its vertices, i.e. iff that interpolated indicator is
 * exactly 1 with zero screen-space derivatives: the fragment shader demotes
 * exactly those fragments. Slots the VS does not write read as 0 (constant
 * zero descriptors), so nothing is culled for them. */
#define PANVK_CULL_IND_SLOT VARYING_SLOT_BOUNDING_BOX0

static bool
lower_cull_dist_store(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_store_output)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location != VARYING_SLOT_CULL_DIST0 &&
       sem.location != VARYING_SLOT_CULL_DIST1)
      return false;

   nir_src *off = nir_get_io_offset_src(intr);
   assert(nir_src_is_const(*off));
   const unsigned slot =
      sem.location - VARYING_SLOT_CULL_DIST0 + nir_src_as_uint(*off);

   b->cursor = nir_after_instr(&intr->instr);
   nir_def *v = intr->src[0].ssa;
   nir_def *ind = nir_b2fN(b, nir_flt_imm(b, v, 0.0), 32);
   nir_store_output(b, ind, nir_imm_int(b, 0),
                    .base = *(unsigned *)data + slot,
                    .component = nir_intrinsic_component(intr),
                    .write_mask = nir_intrinsic_write_mask(intr),
                    .src_type = nir_type_float32,
                    .io_semantics.location = PANVK_CULL_IND_SLOT + slot,
                    .io_semantics.num_slots = 1);
   return true;
}

static void
panvk_lower_cull_dist_vs(nir_shader *nir)
{
   const unsigned n = nir->info.cull_distance_array_size;
   if (!n)
      return;

   /* Pad the indicator slots to full vec4s (the FS reads whole vec4s),
    * before the real stores so these never override them. */
   unsigned ind_base = nir->num_outputs;
   nir->num_outputs += 2;
   nir_builder b =
      nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(nir)));
   for (unsigned c = 0; c < align(n, 4); c++) {
      nir_store_output(&b, nir_imm_float(&b, 0.0), nir_imm_int(&b, 0),
                       .base = ind_base + c / 4,
                       .component = c % 4, .src_type = nir_type_float32,
                       .io_semantics.location = PANVK_CULL_IND_SLOT + c / 4,
                       .io_semantics.num_slots = 1);
   }

   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_cull_dist_store,
            nir_metadata_control_flow, &ind_base);
   nir->info.outputs_written |=
      BITFIELD64_RANGE(PANVK_CULL_IND_SLOT, DIV_ROUND_UP(n, 4));
}

/* FS clip test (shaderClipDistance under PANVK_DEBUG=dxvk): discard where an
 * enabled interpolated clip distance is negative. Reuses the driver
 * locations of the FS's own CLIP_DIST reads (after panvk_split_clip_cull_io
 * they are single-slot), else takes new ones. */
static void
panvk_lower_clip_fs(nir_shader *nir, unsigned clip_mask)
{
   int base[2] = {-1, -1};
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *i = nir_instr_as_intrinsic(instr);
         if (i->intrinsic != nir_intrinsic_load_input &&
             i->intrinsic != nir_intrinsic_load_interpolated_input)
            continue;
         const nir_io_semantics sem = nir_intrinsic_io_semantics(i);
         if ((sem.location == VARYING_SLOT_CLIP_DIST0 ||
              sem.location == VARYING_SLOT_CLIP_DIST1) && sem.num_slots == 1)
            base[sem.location - VARYING_SLOT_CLIP_DIST0] =
               nir_intrinsic_base(i);
      }
   }

   nir_builder b =
      nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(nir)));
   nir_def *bary = nir_load_barycentric_pixel(&b, 32,
                                              .interp_mode = INTERP_MODE_NONE);
   nir_def *clipped = nir_imm_false(&b);
   for (unsigned s = 0; s < 2; s++) {
      const unsigned m = (clip_mask >> (s * 4)) & 0xf;
      if (!m)
         continue;
      if (base[s] < 0)
         base[s] = nir->num_inputs++;
      nir_def *v = nir_load_interpolated_input(
         &b, 4, 32, bary, nir_imm_int(&b, 0), .base = base[s], .component = 0,
         .dest_type = nir_type_float32,
         .io_semantics.location = VARYING_SLOT_CLIP_DIST0 + s,
         .io_semantics.num_slots = 1);
      for (unsigned c = 0; c < 4; c++) {
         if (m & BITFIELD_BIT(c))
            clipped = nir_ior(&b, clipped,
                              nir_flt_imm(&b, nir_channel(&b, v, c), 0.0));
      }
      nir->info.inputs_read |= BITFIELD64_BIT(VARYING_SLOT_CLIP_DIST0 + s);
   }
   nir_discard_if(&b, clipped);
   nir->info.fs.uses_discard = true;
}

static void
panvk_lower_cull_dist_fs(nir_shader *nir, unsigned slot_mask)
{
   nir_builder b =
      nir_builder_at(nir_before_impl(nir_shader_get_entrypoint(nir)));
   nir_def *bary = nir_load_barycentric_pixel(&b, 32,
                                              .interp_mode = INTERP_MODE_NONE);
   nir_def *culled = nir_imm_false(&b);

   for (unsigned s = 0; s < 2; s++) {
      if (!(slot_mask & BITFIELD_BIT(s)))
         continue;

      nir_def *v = nir_load_interpolated_input(
         &b, 4, 32, bary, nir_imm_int(&b, 0), .base = nir->num_inputs++,
         .component = 0, .dest_type = nir_type_float32,
         .io_semantics.location = PANVK_CULL_IND_SLOT + s,
         .io_semantics.num_slots = 1);
      nir_def *all_neg = nir_iand(
         &b, nir_feq_imm(&b, v, 1.0),
         nir_iand(&b, nir_feq_imm(&b, nir_ddx(&b, v), 0.0),
                  nir_feq_imm(&b, nir_ddy(&b, v), 0.0)));
      for (unsigned c = 0; c < 4; c++)
         culled = nir_ior(&b, culled, nir_channel(&b, all_neg, c));
      nir->info.inputs_read |= BITFIELD64_BIT(PANVK_CULL_IND_SLOT + s);
   }

   nir_demote_if(&b, culled);
   nir->info.fs.uses_discard = true;
   nir->info.fs.needs_coarse_quad_helper_invocations = true;
}

/* vk_nir merges gl_CullDistance into the gl_ClipDistance array (elements
 * clip_distance_array_size.. of CLIP_DIST0/1). Split it back per component:
 * clip elements stay in CLIP_DIST0/1, cull element i goes to CULL_DIST0/1
 * (i / 4, i % 4), so the FS clip test sees only clip distances and the cull
 * lowering finds its stores. Constant offsets are folded into the slot (a
 * read of element >= 4 is otherwise a two-slot load, which
 * pan_nir_lower_fs_inputs() does not take). VS stores, FS loads. */
static bool
split_clip_cull_io(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const bool fs = b->shader->info.stage == MESA_SHADER_FRAGMENT;
   const bool is_load = intr->intrinsic == nir_intrinsic_load_input ||
                        intr->intrinsic == nir_intrinsic_load_interpolated_input;
   if (fs ? !is_load : intr->intrinsic != nir_intrinsic_store_output)
      return false;

   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location != VARYING_SLOT_CLIP_DIST0 &&
       sem.location != VARYING_SLOT_CLIP_DIST1)
      return false;

   nir_src *off = nir_get_io_offset_src(intr);
   if (!nir_src_is_const(*off))
      return false;

   const unsigned clip_n = b->shader->info.clip_distance_array_size;
   const unsigned first = (sem.location - VARYING_SLOT_CLIP_DIST0 +
                           nir_src_as_uint(*off)) * 4 +
                          nir_intrinsic_component(intr);
   const unsigned n = is_load ? intr->def.num_components
                              : intr->src[0].ssa->num_components;
   const unsigned base = nir_intrinsic_base(intr) -
                         (sem.location - VARYING_SLOT_CLIP_DIST0);
   int *cull_base = data;

   if (sem.num_slots == 1 && nir_src_as_uint(*off) == 0 &&
       (first + n <= clip_n || first >= clip_n + 8))
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *chans[4] = {NULL};
   for (unsigned c = 0; c < n; c++) {
      if (!is_load && !(nir_intrinsic_write_mask(intr) & BITFIELD_BIT(c)))
         continue;

      const unsigned e = first + c;
      nir_io_semantics s2 = sem;
      unsigned comp;
      if (e < clip_n) {
         s2.location = VARYING_SLOT_CLIP_DIST0 + e / 4;
         comp = e % 4;
      } else {
         s2.location = VARYING_SLOT_CULL_DIST0 + (e - clip_n) / 4;
         comp = (e - clip_n) % 4;
      }
      s2.num_slots = 1;
      unsigned slot_base;
      if (s2.location >= VARYING_SLOT_CULL_DIST0) {
         /* New slots: driver locations past the shader's own. */
         if (*cull_base < 0) {
            unsigned *num = fs ? &b->shader->num_inputs
                               : &b->shader->num_outputs;
            *cull_base = *num;
            *num += 2;
         }
         slot_base = *cull_base + (s2.location - VARYING_SLOT_CULL_DIST0);
      } else {
         slot_base = base + (s2.location - VARYING_SLOT_CLIP_DIST0);
      }

      if (is_load) {
         nir_intrinsic_instr *ld = nir_intrinsic_instr_create(
            b->shader, intr->intrinsic);
         ld->num_components = 1;
         nir_def_init(&ld->instr, &ld->def, 1, intr->def.bit_size);
         if (intr->intrinsic == nir_intrinsic_load_interpolated_input)
            ld->src[0] = nir_src_for_ssa(intr->src[0].ssa);
         ld->src[intr->intrinsic == nir_intrinsic_load_interpolated_input]
            = nir_src_for_ssa(nir_imm_int(b, 0));
         nir_intrinsic_set_base(ld, slot_base);
         nir_intrinsic_set_component(ld, comp);
         nir_intrinsic_set_dest_type(ld, nir_intrinsic_dest_type(intr));
         nir_intrinsic_set_io_semantics(ld, s2);
         nir_builder_instr_insert(b, &ld->instr);
         chans[c] = &ld->def;
      } else {
         nir_store_output(b, nir_channel(b, intr->src[0].ssa, c),
                          nir_imm_int(b, 0), .base = slot_base,
                          .component = comp,
                          .src_type = nir_intrinsic_src_type(intr),
                          .io_semantics = s2);
      }
   }

   if (is_load)
      nir_def_replace(&intr->def, nir_vec(b, chans, n));
   else
      nir_instr_remove(&intr->instr);
   return true;
}

static void
panvk_split_clip_cull_io(nir_shader *nir)
{
   int cull_base = -1;
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, split_clip_cull_io,
            nir_metadata_control_flow, &cull_base);
   if (nir->info.stage == MESA_SHADER_VERTEX) {
      uint64_t w = 0;
      nir_foreach_function_impl(impl, nir) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *i = nir_instr_as_intrinsic(instr);
               if (i->intrinsic == nir_intrinsic_store_output)
                  w |= BITFIELD64_BIT(nir_intrinsic_io_semantics(i).location);
            }
         }
      }
      const uint64_t cc = BITFIELD64_RANGE(VARYING_SLOT_CLIP_DIST0, 2) |
                          BITFIELD64_RANGE(VARYING_SLOT_CULL_DIST0, 2);
      nir->info.outputs_written = (nir->info.outputs_written & ~cc) | (w & cc);
   } else {
      nir->info.inputs_read |=
         nir->info.cull_distance_array_size
            ? BITFIELD64_RANGE(VARYING_SLOT_CULL_DIST0,
                               DIV_ROUND_UP(nir->info.cull_distance_array_size, 4))
            : 0;
   }
}

/* LOCAL (Valkyrie, RP4-90 perf): drop VS clip-distance slots whose every
 * store is the constant 0. DXVK's D3D9 vertex shaders always write
 * gl_ClipDistance[6]; planes that are not enabled get 0 (after the
 * clipPlaneCount specialization constant folds), and with no hardware clip
 * planes on Mali every written component costs a fragment-shader discard,
 * which forces late depth/stencil updates and turns off forward pixel kill
 * for the whole draw. A distance of 0 never clips, and an FS that reads a
 * slot the VS does not write gets 0 as well (link-time attribute
 * descriptors), so dropping such a slot changes no result. Only for the HW
 * VS variant without transform feedback (XFB captures the stored value).
 * Runs after panvk_split_clip_cull_io() (single-slot stores). */
static void
panvk_drop_zero_clip_stores(nir_shader *nir)
{
   if (nir->xfb_info || PANVK_DEBUG(NO_CLIP_DROP))
      return;

   /* bit s: slot CLIP_DIST0 + s has a store that is not all constant 0 */
   unsigned live = 0, written = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *i = nir_instr_as_intrinsic(instr);
            if (i->intrinsic != nir_intrinsic_store_output)
               continue;
            const nir_io_semantics sem = nir_intrinsic_io_semantics(i);
            if (sem.location != VARYING_SLOT_CLIP_DIST0 &&
                sem.location != VARYING_SLOT_CLIP_DIST1)
               continue;
            const unsigned slot = sem.location - VARYING_SLOT_CLIP_DIST0;
            written |= BITFIELD_BIT(slot);
            if (sem.num_slots != 1 ||
                !nir_src_is_const(*nir_get_io_offset_src(i))) {
               live |= 0x3;
               continue;
            }
            const unsigned wm = nir_intrinsic_write_mask(i);
            for (unsigned c = 0; c < i->src[0].ssa->num_components; c++) {
               if (!(wm & BITFIELD_BIT(c)))
                  continue;
               nir_scalar sc = nir_scalar_chase_movs(
                  nir_get_scalar(i->src[0].ssa, c));
               if (!nir_scalar_is_const(sc) ||
                   nir_scalar_as_float(sc) != 0.0)
                  live |= BITFIELD_BIT(slot);
            }
         }
      }
   }

   const unsigned drop = written & ~live;
   if (!drop)
      return;

   nir_foreach_function_impl(impl, nir) {
      bool progress = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *i = nir_instr_as_intrinsic(instr);
            if (i->intrinsic != nir_intrinsic_store_output)
               continue;
            const nir_io_semantics sem = nir_intrinsic_io_semantics(i);
            if ((sem.location == VARYING_SLOT_CLIP_DIST0 ||
                 sem.location == VARYING_SLOT_CLIP_DIST1) &&
                (drop & BITFIELD_BIT(sem.location - VARYING_SLOT_CLIP_DIST0))) {
               nir_instr_remove(instr);
               progress = true;
            }
         }
      }
      nir_progress(progress, impl, nir_metadata_control_flow);
   }
   for (unsigned s = 0; s < 2; s++) {
      if (drop & BITFIELD_BIT(s))
         nir->info.outputs_written &=
            ~BITFIELD64_BIT(VARYING_SLOT_CLIP_DIST0 + s);
   }
}
#endif


#if PAN_ARCH == 9
/* LOCAL (Valkyrie, RP4-93): I/O lowering of the tessellation stages. libpoly
 * addresses TCS outputs and TES inputs in memory and takes indirect offsets
 * and vertex indices, so only the TES outputs (a hardware VS's varyings) get
 * their indirect derefs lowered. */
static void
panvk_lower_tess_io(nir_shader *nir)
{
   NIR_PASS(_, nir, nir_lower_var_copies);
   if (nir->info.stage == MESA_SHADER_TESS_EVAL) {
      NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
               nir_var_shader_out, UINT32_MAX);
   }
   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
            glsl_type_size, nir_lower_io_lower_64bit_to_32);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_dce);
}

/* A TCS patch is one workgroup of output_patch_size invocations, which can be
 * more than a G77 subgroup (16): keep the workgroup scope of barriers on the
 * outputs (libpoly narrows barriers that only order outputs to the subgroup,
 * so mark them as ordering global memory too, where the outputs now live). */
static bool
panvk_tcs_widen_barrier(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (intr->intrinsic != nir_intrinsic_barrier)
      return false;

   nir_variable_mode modes = nir_intrinsic_memory_modes(intr);
   if (!(modes & nir_var_shader_out))
      return false;

   nir_intrinsic_set_memory_modes(intr, modes | nir_var_mem_global);
   if (nir_intrinsic_execution_scope(intr) < SCOPE_WORKGROUP)
      nir_intrinsic_set_execution_scope(intr, SCOPE_WORKGROUP);
   if (nir_intrinsic_memory_scope(intr) < SCOPE_WORKGROUP)
      nir_intrinsic_set_memory_scope(intr, SCOPE_WORKGROUP);
   return true;
}

/* The TES as the IDVS vertex shader runs for vertex IDs past the points of
 * a patch too (IDVS shades groups of 4 IDs): a TES with side effects (or
 * loops, whose bounds may come from garbage) only runs its body for real
 * points: vertex ID = patch * POLY_TES_PATCH_ID_STRIDE + point, point below
 * the patch's point count (poly_tess_params::point_counts). */
static bool
panvk_lower_tes_point_guard(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);

   if (!panvk_nir_has_loop(impl) && !nir->info.writes_memory)
      return nir_no_progress(impl);

   nir_cf_list body;
   nir_cf_list_extract(&body, &impl->body);

   nir_builder b = nir_builder_at(nir_after_impl(impl));
   nir_def *p = nir_load_tess_param_buffer_poly(&b);
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *patch = nir_udiv_imm(&b, vid, POLY_TES_PATCH_ID_STRIDE);
   nir_def *point = nir_umod_imm(&b, vid, POLY_TES_PATCH_ID_STRIDE);
   nir_def *nr = nir_load_global_constant(
      &b, 1, 32,
      nir_iadd_imm(&b, p, offsetof(struct poly_tess_params, nr_patches)),
      .align_mul = 4);
   nir_def *counts = nir_load_global_constant(
      &b, 1, 64,
      nir_iadd_imm(&b, p, offsetof(struct poly_tess_params, point_counts)),
      .align_mul = 4);
   nir_if *range_if = nir_push_if(&b, nir_ult(&b, patch, nr));
   nir_def *n = nir_load_global(
      &b, 1, 32,
      nir_iadd(&b, counts, nir_u2u64(&b, nir_imul_imm(&b, patch, 4))),
      .align_mul = 4);
   nir_def *point_ok = nir_ult(&b, point, n);
   nir_pop_if(&b, range_if);
   nir_def *alive = nir_if_phi(&b, point_ok, nir_imm_false(&b));

   nir_if *nif = nir_push_if(&b, alive);
   nir_cf_reinsert(&body, b.cursor);
   b.cursor = nir_after_cf_list(&nif->then_list);
   nir_pop_if(&b, nif);

   nir_progress(true, impl, nir_metadata_none);
   nir_shader_gather_info(nir, impl);
   return true;
}

/* The TES SW variant (compute, before a GS) runs once per index of the
 * tessellator's index buffer: its vertex ID (patch * POLY_TES_PATCH_ID_STRIDE
 * + point) is pulled from that index buffer, as for a SW VS. */
static bool
panvk_lower_tes_sw_vertex_id(nir_builder *b, nir_intrinsic_instr *intr,
                             void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_vertex_id)
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *id = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_def_replace(&intr->def, poly_nir_load_vertex_id(b, id));
   return true;
}

/* A TCS patch is output_patch_size invocations (often 3 or 4): one patch per
 * workgroup leaves most of a 16-wide G77 warp idle and cannot merge
 * workgroups (barriers). Pack patches_per_wg patches into one workgroup:
 * patch = workgroup.x * patches_per_wg + local.x / output_patch_size,
 * invocation = local.x % output_patch_size. The lanes past the last patch of
 * an instance redo the last patch (same outputs, same values), so this is
 * only done for a TCS without other memory writes. */
struct panvk_tcs_pack {
   unsigned ops, k;
};

static bool
panvk_tcs_pack_ids(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct panvk_tcs_pack *pk = data;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_workgroup_id: {
      b->cursor = nir_after_instr(&intr->instr);
      nir_def *wg = &intr->def;
      nir_def *local = nir_channel(b, nir_load_local_invocation_id(b), 0);
      nir_def *patch = nir_iadd(b, nir_imul_imm(b, nir_channel(b, wg, 0), pk->k),
                                nir_udiv_imm(b, local, pk->ops));
      nir_def *ppi = nir_load_global_constant(
         b, 1, 32,
         nir_iadd_imm(b, nir_load_tess_param_buffer_poly(b),
                      offsetof(struct poly_tess_params,
                               patches_per_instance)),
         .align_mul = 4);
      patch = nir_umin(b, patch, nir_iadd_imm(b, ppi, -1));
      nir_def *v = nir_vec3(b, patch, nir_channel(b, wg, 1),
                            nir_channel(b, wg, 2));
      nir_def_rewrite_uses_after(wg, v);
      return true;
   }
   case nir_intrinsic_load_local_invocation_id: {
      b->cursor = nir_after_instr(&intr->instr);
      nir_def *x = nir_umod_imm(b, nir_channel(b, &intr->def, 0), pk->ops);
      nir_def *v = nir_vec3(b, x, nir_imm_int(b, 0), nir_imm_int(b, 0));
      nir_def_rewrite_uses_after(&intr->def, v);
      return true;
   }
   default:
      return false;
   }
}

static unsigned
panvk_tcs_pack_patches(nir_shader *nir, unsigned ops, bool writes_memory)
{
   const unsigned k = writes_memory ? 1 : MAX2(64 / MAX2(ops, 1), 1);
   if (k == 1)
      return 1;

   /* Collect first: the pass adds loads of the same intrinsics. */
   struct panvk_tcs_pack pk = {.ops = ops, .k = k};
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);
   struct util_dynarray list = UTIL_DYNARRAY_INIT;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             (nir_instr_as_intrinsic(instr)->intrinsic ==
                 nir_intrinsic_load_workgroup_id ||
              nir_instr_as_intrinsic(instr)->intrinsic ==
                 nir_intrinsic_load_local_invocation_id))
            util_dynarray_append(&list, nir_instr_as_intrinsic(instr));
      }
   }
   util_dynarray_foreach(&list, nir_intrinsic_instr *, it)
      panvk_tcs_pack_ids(&b, *it, &pk);
   util_dynarray_fini(&list);
   nir_progress(true, impl, nir_metadata_none);
   return k;
}

static void
panvk_record_tess_info(struct panvk_shader *shader, const nir_shader *nir)
{
   shader->tess_info = (struct panvk_tess_info){
      .mode = nir->info.tess._primitive_mode,
      .spacing = nir->info.tess.spacing,
      .points = nir->info.tess.point_mode,
      .ccw = nir->info.tess.ccw,
   };
}
#endif

static VkResult
panvk_compile_shader(struct panvk_device *dev,
                     struct vk_shader_compile_info *info,
                     const struct vk_graphics_pipeline_state *state,
                     const struct pan_varying_layout *vs_varying_layout,
                     const uint32_t *noperspective_varyings,
                     const VkAllocationCallbacks *pAllocator,
                     struct vk_shader **shader_out)
{
   struct panvk_physical_device *phys_dev =
      to_panvk_physical_device(dev->vk.physical);

   struct panvk_shader *shader;
   VkResult result;

   size_t size =
      sizeof(struct panvk_shader) + sizeof(struct panvk_shader_variant) *
                                       panvk_shader_num_variants(info->stage);
   shader = vk_shader_zalloc(&dev->vk, &panvk_shader_ops, info->stage,
                             pAllocator, size);
   if (shader == NULL)
      return panvk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   nir_variable_mode robust_modes = 0;
   if (info->robustness->uniform_buffers != VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT)
      robust_modes |= nir_var_mem_ubo;
   if (info->robustness->storage_buffers != VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT)
      robust_modes |= nir_var_mem_ssbo;

   struct pan_compile_inputs inputs = {
      .arch = PAN_ARCH,
      .model = phys_dev->model,
      .view_mask = (state && state->rp) ? state->mv->view_mask : 0,
      .robust_modes = robust_modes,
      .robust_descriptors = dev->vk.enabled_features.nullDescriptor,
   };

   /* LOCAL (Valkyrie, RP4-71, RP4-93 for the TES): keep what the
    * passthrough GS needs. */
   if ((info->stage == MESA_SHADER_VERTEX ||
        info->stage == MESA_SHADER_TESS_EVAL) &&
       info->nir->xfb_info && info->nir->xfb_info->output_count) {
      size_t sz = nir_xfb_info_size(info->nir->xfb_info->output_count);
      shader->xfb.info = malloc(sz);
      if (!shader->xfb.info) {
         vk_shader_free(&dev->vk, pAllocator, &shader->vk);
         return panvk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      memcpy(shader->xfb.info, info->nir->xfb_info, sz);
      for (unsigned i = 0; i < 4; i++)
         shader->xfb.stride[i] = info->nir->info.xfb_stride[i];
   }
   if (info->stage == MESA_SHADER_TESS_EVAL) {
      shader->xfb.clip_n = info->nir->info.clip_distance_array_size;
      shader->xfb.cull_n = info->nir->info.cull_distance_array_size;
   }

   switch (info->stage) {
   case MESA_SHADER_VERTEX: {
      VkShaderStageFlags next_stage_mask = info->next_stage_mask;

      /* LOCAL (Valkyrie, RP4-90): every passthrough GS (XFB, polygon mode)
       * copies the merged clip/cull array with these sizes. */
      shader->xfb.clip_n = info->nir->info.clip_distance_array_size;
      shader->xfb.cull_n = info->nir->info.cull_distance_array_size;

      /* Transform feedback is layered on top of geometry shaders. If there
       * is not a geometry shader in the pipeline, we will compile a geometry
       * shader for the purpose. Update the next_stage mask accordingly.
       */
      if (info->nir->xfb_info != NULL)
         next_stage_mask |= VK_SHADER_STAGE_GEOMETRY_BIT;

      /* If this VS might get paired with a geometry or tessellation shader
       * then we'll use the compute version in that case.
       */
      const bool needs_compute_vs =
         (next_stage_mask & (VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
                             VK_SHADER_STAGE_GEOMETRY_BIT)) ||
         panvk_vs_needs_polymode_gs(&dev->vk, state);

      panvk_lower_nir(dev, info->nir, info->set_layout_count,
                      info->set_layouts, info->robustness,
                      state, &shader->desc_info);

      STATIC_ASSERT(PANVK_VS_VARIANT_HW == 0);
      STATIC_ASSERT(PANVK_VS_VARIANT_SW == 1);
      const enum panvk_vs_variant last_variant =
         needs_compute_vs ? PANVK_VS_VARIANT_SW : PANVK_VS_VARIANT_HW;

      for (enum panvk_vs_variant v = 0; v <= last_variant; v++) {
         struct panvk_shader_variant *variant = &shader->variants[v];

         struct pan_compile_inputs variant_inputs = inputs;

         /* Each variant gets its own NIR. To save an extra clone, we use the
          * original NIR for the last stage.
          */
         const bool clone_nir = (v != last_variant);
         nir_shader *nir =
            clone_nir ? nir_shader_clone(NULL, info->nir) : info->nir;

#if PAN_ARCH == 9
         if (v == PANVK_VS_VARIANT_HW && variant_inputs.view_mask)
            NIR_PASS(_, nir, panvk_nir_lower_jm_multiview);
#elif PAN_ARCH >= 10 && PAN_ARCH < 14
         /* TODO: We need a new plan for GS + multiview */
         if (v == PANVK_VS_VARIANT_HW && variant_inputs.view_mask) {
            nir_lower_multiview_options options = {
               .view_mask = variant_inputs.view_mask,
               .allowed_per_view_outputs = ~0
            };

            /* The only case where this should fail is with memory/image
             * writes, which we don't support in vertex shaders
             */
            assert(nir_can_lower_multiview(nir, options));
            NIR_PASS(_, nir, nir_lower_multiview, options);

            /* Pull output writes out of the loop and give them constant
             * offsets for pan_lower_store_components
             */
            NIR_PASS(_, nir, nir_lower_io_vars_to_temporaries,
                     nir_shader_get_entrypoint(nir), nir_var_shader_out);
            NIR_PASS(_, nir, nir_lower_global_vars_to_local);
         }
#endif

         /* We need the driver_location to match the vertex attribute
          * location, so we can use the attribute layout described by
          * vk_vertex_input_state where there are holes in the attribute
          * locations.
          */
         nir_foreach_shader_in_variable(var, nir) {
            assert(var->data.location >= VERT_ATTRIB_GENERIC0 &&
                   var->data.location <= VERT_ATTRIB_GENERIC15);
            var->data.driver_location =
               var->data.location - VERT_ATTRIB_GENERIC0;
         }
         nir_assign_io_var_locations(nir, nir_var_shader_out);

         panvk_lower_nir_io(nir);

#if PAN_ARCH == 9
         /* LOCAL (Valkyrie, RP4-90): cull distances, see
          * panvk_lower_cull_dist_vs(). */
         /* The SW VS keeps the merged array: the passthrough GS reads it. */
         if (v == PANVK_VS_VARIANT_HW && PANVK_DEBUG(DXVK)) {
            panvk_split_clip_cull_io(nir);
            panvk_drop_zero_clip_stores(nir);
         }
         if (v == PANVK_VS_VARIANT_HW && PANVK_DEBUG(DXVK) &&
             dev->vk.enabled_features.shaderCullDistance)
            panvk_lower_cull_dist_vs(nir);
#endif

         /* TODO: mediump IO with SW VS and libpoly */
         if (v == PANVK_VS_VARIANT_HW)
            pan_nir_lower_mediump_io(nir);

         /* This somehow folds the location for multi-slot nir_load/nir_store */
         NIR_PASS(_, nir, nir_opt_constant_folding);

         struct pan_varying_layout varying_layout;
         pan_varying_collect_formats(&varying_layout, nir, PAN_ARCH,
                                     v == PANVK_VS_VARIANT_SW);
         pan_build_varying_layout_compact(&varying_layout, nir, PAN_ARCH);
         variant_inputs.varying_layout = &varying_layout;

         if (v == PANVK_VS_VARIANT_SW)
            panvk_nir_lower_compute_vs(nir);

#if PAN_ARCH == 9
         if (v == PANVK_VS_VARIANT_HW && PANVK_DEBUG(DXVK) &&
             info->robustness->vertex_inputs ==
                VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT)
            NIR_PASS(_, nir, panvk_v9_lower_robust_vs_inputs);
         if (v == PANVK_VS_VARIANT_HW) {
            NIR_PASS(_, nir, panvk_lower_vs_vertex_guard,
                     info->robustness->vertex_inputs !=
                        VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT);
         }
#endif

         variant->own_bin = true;

         result = panvk_compile_nir(dev, nir, info->internal_flags, &variant_inputs,
                                    state, noperspective_varyings,
                                    &shader->desc_info, variant);

         /* If we cloned, it's our job to clean up */
         if (clone_nir)
            ralloc_free(nir);

         if (result != VK_SUCCESS) {
            panvk_shader_destroy(&dev->vk, &shader->vk, pAllocator);
            return result;
         }

         /* We dispatch SW VS with 1x1x1 workgroups and rely on workgroup
          * merging. Nothing an application VS can do should inhibit merging.
          */
         if (v == PANVK_VS_VARIANT_SW)
            assert(variant->info.cs.allow_merging_workgroups);
      }
      break;
   }

   case MESA_SHADER_GEOMETRY: {
      /* TODO: Multiview (v9 runs the GS once per view, see below) */
      assert(PAN_ARCH == 9 || inputs.view_mask == 0);

      nir_shader *main = info->nir;

      panvk_lower_nir(dev, main, info->set_layout_count,
                      info->set_layouts, info->robustness,
                      state, &shader->desc_info);

      nir_assign_io_var_locations(main, nir_var_shader_in);
      nir_assign_io_var_locations(main, nir_var_shader_out);
      panvk_lower_nir_io(main);

      /* LOCAL (Valkyrie, RP4-72): before the lowering replaces it. */
      bool reads_primitive_id = false;
      nir_foreach_function_impl(impl, main) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(instr)->intrinsic ==
                      nir_intrinsic_load_primitive_id)
                  reads_primitive_id = true;
            }
         }
      }

      nir_shader *count = NULL, *rast = NULL, *pre = NULL;
      NIR_PASS(_, main, poly_nir_lower_gs, &count, &rast, &pre,
               &shader->gs_info);
      shader->gs_info.reads_primitive_id = reads_primitive_id;

      assert(!pre || pre->info.stage == MESA_SHADER_COMPUTE);
      panvk_nir_make_compute_shader(count);
      panvk_nir_make_compute_shader(main);
      assert(rast->info.stage == MESA_SHADER_VERTEX);

      if (rast) {
         pan_nir_lower_mediump_io(rast);

#if PAN_ARCH == 9
         /* LOCAL (Valkyrie, RP4-71): a GS that writes no position would give
          * an empty rasterization shader, and a draw without a vertex
          * shader is skipped, pre-GS program (XFB, queries) included. Write
          * a NaN position (culled) to keep the draw. */
         if (!(rast->info.outputs_written & VARYING_BIT_POS)) {
            nir_function_impl *impl = nir_shader_get_entrypoint(rast);
            nir_builder b = nir_builder_at(nir_before_impl(impl));
            nir_store_output(&b, nir_imm_vec4(&b, NAN, NAN, NAN, NAN),
                             nir_imm_int(&b, 0),
                             .io_semantics.location = VARYING_SLOT_POS,
                             .io_semantics.num_slots = 1,
                             .src_type = nir_type_float32);
            rast->info.outputs_written |= VARYING_BIT_POS;
            nir_progress(true, impl, nir_metadata_control_flow);
         }
#endif

#if PAN_ARCH == 9
         /* LOCAL (Valkyrie, RP4-71 M2): multiview with a GS on v9, same as
          * panvk_nir_lower_jm_multiview() for a plain VS: the rasterization
          * draw of view N bins into the tiler context of layer N. */
         if (inputs.view_mask &&
             !(rast->info.outputs_written & VARYING_BIT_LAYER)) {
            nir_function_impl *impl = nir_shader_get_entrypoint(rast);
            nir_builder b = nir_builder_at(nir_after_impl(impl));
            nir_store_output(&b, nir_load_view_index(&b), nir_imm_int(&b, 0),
                             .io_semantics.location = VARYING_SLOT_LAYER,
                             .io_semantics.num_slots = 1,
                             .src_type = nir_type_int32);
            rast->info.outputs_written |= VARYING_BIT_LAYER;
            nir_progress(true, impl, nir_metadata_control_flow);
         }
#endif

         /* The GS rasterization needs proper bases later on */
         NIR_PASS(_, rast, nir_recompute_io_bases, nir_var_shader_out);
      }

      struct {
         nir_shader *in;
         struct panvk_shader_variant *out;
      } variants[] = {
         {main, &shader->variants[PANVK_GS_VARIANT_MAIN]},
         {pre, &shader->variants[PANVK_GS_VARIANT_PRE]},
         {count, &shader->variants[PANVK_GS_VARIANT_COUNT]},
         {rast, &shader->variants[PANVK_GS_VARIANT_RAST]},
      };

      for (unsigned v = 0; v < ARRAY_SIZE(variants); ++v) {
         if (variants[v].in == NULL)
            continue;

         struct pan_compile_inputs variant_inputs = inputs;

         nir_shader *nir = variants[v].in;
         struct panvk_shader_variant *variant = variants[v].out;

         NIR_PASS(_, nir, poly_nir_lower_sysvals);
         NIR_PASS(_, nir, nir_lower_global_vars_to_local);

         variant->own_bin = true;

#if PAN_ARCH == 9
         /* LOCAL (Valkyrie, RP4-90): cull distances of the GS output. */
         if (variant - shader->variants == PANVK_GS_VARIANT_RAST &&
             PANVK_DEBUG(DXVK)) {
            /* multiViewport, see panvk_lower_gs_viewport_select(). */
            if (dev->vk.enabled_features.multiViewport &&
                (nir->info.outputs_written & VARYING_BIT_VIEWPORT))
               panvk_lower_gs_viewport_select(nir);
            panvk_split_clip_cull_io(nir);
            if (dev->vk.enabled_features.shaderCullDistance)
               panvk_lower_cull_dist_vs(nir);
         }
#endif

         struct pan_varying_layout varying_layout;
         if (variant - shader->variants == PANVK_GS_VARIANT_RAST &&
             vs_varying_layout) {
            /* LOCAL (Valkyrie, RP4-71): XFB passthrough GS, which takes the
             * place of a VS the FS was linked against: write the VS's
             * varying layout. */
#if PAN_ARCH == 9
            NIR_PASS(_, nir, panvk_lower_vs_vertex_guard, true);
#endif
            varying_layout = *vs_varying_layout;
            NIR_PASS(_, nir, panvk_nir_remap_outputs_to_layout,
                     &varying_layout);
            variant_inputs.varying_layout = &varying_layout;
         } else if (variant - shader->variants == PANVK_GS_VARIANT_RAST) {
#if PAN_ARCH == 9
            /* LOCAL (Valkyrie): the rasterization shader is an IDVS vertex
             * shader re-running the GS, and keeps the GS side effects: the
             * vertex IDs IDVS shades past the draw (groups of 4) must not
             * run them, nor read input primitives past the end. It has no
             * vertex attributes, hence "robust". */
            NIR_PASS(_, nir, panvk_lower_vs_vertex_guard, true);
#endif
            pan_varying_collect_formats(&varying_layout, nir, PAN_ARCH, false);
            pan_build_varying_layout_compact(&varying_layout, nir, PAN_ARCH);
            variant_inputs.varying_layout = &varying_layout;
         }

         result = panvk_compile_nir(dev, nir, info->internal_flags,
                                    &variant_inputs, state,
                                    noperspective_varyings, &shader->desc_info,
                                    variant);

         /* We dispatch GS compute shaders with 1x1x1 workgroups and rely on
          * workgroup merging. Nothing an application GS can do should inhibit
          * merging.
          */
         if (nir->info.stage == MESA_SHADER_COMPUTE)
            assert(variant->info.cs.allow_merging_workgroups);

         if (result != VK_SUCCESS)
            break;
      }

      /* All of the variants except MAIN are cloned shaders, so we are
       * responsible for freeing them */
      for (unsigned v = 1; v < ARRAY_SIZE(variants); ++v)
         ralloc_free(variants[v].in);

      if (result != VK_SUCCESS) {
         panvk_shader_destroy(&dev->vk, &shader->vk, pAllocator);
         return result;
      }

      break;
   }

#if PAN_ARCH == 9
   /* LOCAL (Valkyrie, RP4-93): tessellation by compute emulation. The TCS
    * runs as a compute shader, one workgroup of output_patch_size
    * invocations per patch, reading the SW VS outputs and writing its
    * outputs to memory (poly_nir_lower_tcs). */
   case MESA_SHADER_TESS_CTRL: {
      nir_shader *nir = info->nir;
      struct panvk_shader_variant *variant = &shader->variants[0];

      panvk_lower_nir(dev, nir, info->set_layout_count, info->set_layouts,
                      info->robustness, state, &shader->desc_info);

      nir_assign_io_var_locations(nir, nir_var_shader_in);
      nir_assign_io_var_locations(nir, nir_var_shader_out);
      panvk_lower_tess_io(nir);
      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

      panvk_record_tess_info(shader, nir);
      shader->tcs.output_patch_size = nir->info.tess.tcs_vertices_out;
      shader->tcs.per_vertex_outputs = poly_tcs_per_vertex_outputs(nir);
      shader->tcs.nr_patch_outputs =
         util_last_bit(nir->info.patch_outputs_written);
      shader->tcs.output_stride = poly_tcs_output_stride(nir);

      NIR_PASS(_, nir, nir_shader_intrinsics_pass, panvk_tcs_widen_barrier,
               nir_metadata_all, NULL);
      const bool tcs_writes_memory = nir->info.writes_memory;
      NIR_PASS(_, nir, poly_nir_lower_tcs, false);
      shader->tcs.patches_per_wg = panvk_tcs_pack_patches(
         nir, MAX2(shader->tcs.output_patch_size, 1), tcs_writes_memory);
      NIR_PASS(_, nir, poly_nir_lower_sysvals);

      const unsigned wg = MAX2(shader->tcs.output_patch_size, 1) *
                          shader->tcs.patches_per_wg;
      panvk_nir_make_compute_shader(nir);
      nir->info.workgroup_size[0] = wg;
      NIR_PASS(_, nir, nir_lower_global_vars_to_local);

      variant->own_bin = true;
      result = panvk_compile_nir(dev, nir, info->internal_flags, &inputs,
                                 state, noperspective_varyings,
                                 &shader->desc_info, variant);
      if (result != VK_SUCCESS) {
         panvk_shader_destroy(&dev->vk, &shader->vk, pAllocator);
         return result;
      }
      break;
   }

   /* The TES: HW variant = the IDVS vertex shader of the rasterization draw,
    * one vertex per tessellated point (the index buffer the tessellator
    * wrote holds patch * POLY_TES_PATCH_ID_STRIDE + point); SW variant =
    * compute before a GS (or the XFB passthrough GS). */
   case MESA_SHADER_TESS_EVAL: {
      VkShaderStageFlags next_stage_mask = info->next_stage_mask;
      if (info->nir->xfb_info != NULL)
         next_stage_mask |= VK_SHADER_STAGE_GEOMETRY_BIT;
      /* The SW variant also feeds the passthrough GSs (XFB, polygon mode). */
      const bool needs_sw = (next_stage_mask & VK_SHADER_STAGE_GEOMETRY_BIT) ||
                            panvk_vs_needs_polymode_gs(&dev->vk, state);

      panvk_lower_nir(dev, info->nir, info->set_layout_count,
                      info->set_layouts, info->robustness, state,
                      &shader->desc_info);

      panvk_record_tess_info(shader, info->nir);
      if (info->nir->info.tess.tcs_vertices_out) {
         NIR_PASS(_, info->nir, nir_lower_patch_vertices,
                  info->nir->info.tess.tcs_vertices_out, NULL);
      }

      nir_assign_io_var_locations(info->nir, nir_var_shader_in);
      nir_assign_io_var_locations(info->nir, nir_var_shader_out);
      panvk_lower_tess_io(info->nir);
      nir_shader_gather_info(info->nir, nir_shader_get_entrypoint(info->nir));

      const enum panvk_vs_variant last_variant =
         needs_sw ? PANVK_VS_VARIANT_SW : PANVK_VS_VARIANT_HW;

      for (enum panvk_vs_variant v = 0; v <= last_variant; v++) {
         struct panvk_shader_variant *variant = &shader->variants[v];
         struct pan_compile_inputs variant_inputs = inputs;
         const bool clone_nir = (v != last_variant);
         nir_shader *nir =
            clone_nir ? nir_shader_clone(NULL, info->nir) : info->nir;

         if (v == PANVK_VS_VARIANT_HW) {
            NIR_PASS(_, nir, poly_nir_lower_tes, true);
            if (PANVK_DEBUG(DXVK)) {
               panvk_split_clip_cull_io(nir);
               panvk_drop_zero_clip_stores(nir);
               if (dev->vk.enabled_features.shaderCullDistance)
                  panvk_lower_cull_dist_vs(nir);
            }
            pan_nir_lower_mediump_io(nir);
            NIR_PASS(_, nir, nir_opt_constant_folding);
            NIR_PASS(_, nir, nir_recompute_io_bases, nir_var_shader_out);
         } else {
            /* An API GS reads the patch ID as gl_PrimitiveIDIn. */
            if (info->next_stage_mask & VK_SHADER_STAGE_GEOMETRY_BIT)
               nir->info.next_stage = MESA_SHADER_GEOMETRY;
            NIR_PASS(_, nir, poly_nir_lower_tes, false);
            NIR_PASS(_, nir, poly_nir_lower_vs_before_gs);
            NIR_PASS(_, nir, nir_shader_intrinsics_pass,
                     panvk_lower_tes_sw_vertex_id, nir_metadata_control_flow,
                     NULL);
         }

         struct pan_varying_layout varying_layout;
         if (v == PANVK_VS_VARIANT_HW) {
            pan_varying_collect_formats(&varying_layout, nir, PAN_ARCH,
                                        false);
            pan_build_varying_layout_compact(&varying_layout, nir, PAN_ARCH);
            variant_inputs.varying_layout = &varying_layout;
            NIR_PASS(_, nir, panvk_lower_tes_point_guard);
         } else {
            NIR_PASS(_, nir, poly_nir_lower_sysvals);
            panvk_nir_make_compute_shader(nir);
         }

         variant->own_bin = true;
         result = panvk_compile_nir(dev, nir, info->internal_flags,
                                    &variant_inputs, state,
                                    noperspective_varyings,
                                    &shader->desc_info, variant);
         if (clone_nir)
            ralloc_free(nir);

         if (result != VK_SUCCESS) {
            panvk_shader_destroy(&dev->vk, &shader->vk, pAllocator);
            return result;
         }

         if (v == PANVK_VS_VARIANT_SW)
            assert(variant->info.cs.allow_merging_workgroups);
      }
      break;
   }
#endif

   case MESA_SHADER_FRAGMENT: {
      struct panvk_shader_variant *variant =
         (struct panvk_shader_variant *)panvk_shader_only_variant(shader);

      nir_shader *nir = info->nir;

      if (state && state->ms && state->ms->sample_shading_enable)
         nir->info.fs.uses_sample_shading = true;

      /* We need to lower input attachments before we lower descriptors */
      NIR_PASS(_, nir, panvk_per_arch(nir_lower_input_attachment_loads),
               state, &variant->fs.input_attachment_read);

      NIR_PASS(_, nir, panvk_nir_lower_tile_image,
               &variant->fs.tile_image_color_read,
               &variant->fs.tile_image_z_read,
               &variant->fs.tile_image_s_read);

      /* Lower input intrinsics for fragment shaders early to get the max
       * number of varying loads, as this number is required during descriptor
       * lowering for v9+.
       */
      nir_assign_io_var_locations(nir, nir_var_shader_in);

      /* VS (if known) decides the memory layout */
      inputs.varying_layout = vs_varying_layout;

#if PAN_ARCH == 9
      /* LOCAL (Valkyrie, RP4-90): without the VS layout (fast-linked FS
       * library) every varying is an LD_VAR through an attribute descriptor
       * at the start of the FS driver set, and the dummy sampler and the
       * dynamic buffers come after them. Descriptor lowering bakes those
       * indices from fs_varying_attr_desc_count, which was only set after
       * the compile (0 here): the clip/cull inputs added below then moved
       * the sampler and dynamic buffers at draw time, but not in the shader
       * (203 fast_linked_library input attachment dEQP fails with the
       * switch on). Reserve the count up front: the inputs the FS has now
       * plus at most 6 the clip/cull lowering adds (2 cull-distance slots,
       * 2 clip slots, 2 cull indicator slots). */
      uint32_t dxvk_fs_varying_descs = 0;
      if (PANVK_DEBUG(DXVK) && !vs_varying_layout) {
         dxvk_fs_varying_descs = nir->num_inputs + 6;
         shader->desc_info.fs_varying_attr_desc_count = dxvk_fs_varying_descs;
      }
#endif

      panvk_lower_nir(dev, nir, info->set_layout_count, info->set_layouts,
                      info->robustness, state, &shader->desc_info);

      nir_assign_io_var_locations(nir, nir_var_shader_out);
      panvk_lower_nir_io(nir);

#if PAN_ARCH == 9
      /* LOCAL (Valkyrie, RP4-90): shaderClipDistance (PANVK_DEBUG=dxvk) on
       * hardware without clip planes: discard fragments whose interpolated
       * clip distance is negative. With the VS known, read exactly the
       * components it writes (LD_VAR_BUF needs the slot); without it, read
       * all eight through the link-time attribute descriptors, which give
       * 0 for clip distances the VS does not write (no discard). */
      if (PANVK_DEBUG(DXVK))
         panvk_split_clip_cull_io(nir);

      const bool app_discard = nir->info.fs.uses_discard;
      bool clip_lowered = false;

      if (PANVK_DEBUG(DXVK) && !PANVK_DEBUG(NO_FS_CLIP) &&
          dev->vk.enabled_features.shaderClipDistance) {
         unsigned clip_mask = 0xff;
         if (vs_varying_layout) {
            const struct pan_varying_slot *c0 = pan_varying_layout_find_slot(
               vs_varying_layout, VARYING_SLOT_CLIP_DIST0);
            const struct pan_varying_slot *c1 = pan_varying_layout_find_slot(
               vs_varying_layout, VARYING_SLOT_CLIP_DIST1);
            clip_mask = (c0 ? BITFIELD_MASK(c0->ncomps) : 0) |
                        (c1 ? BITFIELD_MASK(c1->ncomps) << 4 : 0);
         }
         if (clip_mask) {
            panvk_lower_clip_fs(nir, clip_mask);
            clip_lowered = true;
         }
      }
      if (PANVK_DEBUG(DXVK) && !PANVK_DEBUG(NO_FS_CLIP) &&
          dev->vk.enabled_features.shaderCullDistance) {
         unsigned cull_slots = 0x3;
         if (vs_varying_layout) {
            cull_slots =
               (pan_varying_layout_find_slot(vs_varying_layout,
                                             PANVK_CULL_IND_SLOT) ? 1 : 0) |
               (pan_varying_layout_find_slot(vs_varying_layout,
                                             PANVK_CULL_IND_SLOT + 1) ? 2 : 0);
         }
         if (cull_slots) {
            panvk_lower_cull_dist_fs(nir, cull_slots);
            clip_lowered = true;
         }
      }
      variant->fs.clip_only_discard =
         clip_lowered && !app_discard && !PANVK_DEBUG(NO_CLIP_DROP);
#endif

      pan_nir_lower_mediump_io(nir);

      /* Lower FS outputs now so that we can lower load_blend_descriptor_pan
       * to a driver-provided FAU instead of using the blend descriptors
       * uploaded by the hardware.  See panvk_vX_blend.c for details.
       */
      NIR_PASS(_, nir, pan_nir_lower_fs_outputs, false, PAN_ARCH, inputs.model,
               0 /* fragcolor_nr_cbufs */);

      variant->own_bin = true;

      result = panvk_compile_nir(dev, nir, info->internal_flags,
                                 &inputs, state, noperspective_varyings,
                                 &shader->desc_info, variant);
      if (result != VK_SUCCESS) {
         panvk_shader_destroy(&dev->vk, &shader->vk, pAllocator);
         return result;
      }

      #if PAN_ARCH >= 9
      /* LD_VAR_BUF[_IMM] has a fixed-size offset, when shaders overflow
       * that they fall back to LD_VAR[_IMM] and require descriptors.
       * TODO: We could only emit descriptors that overflow the offset,
       *       saving a bit of space.
       */
      shader->desc_info.fs_varying_attr_desc_count =
         variant->info.bifrost.uses_ld_var ? nir->num_inputs : 0;
      #endif
#if PAN_ARCH == 9
      /* LOCAL (Valkyrie, RP4-90): keep the count descriptor lowering used,
       * see dxvk_fs_varying_descs above. */
      if (dxvk_fs_varying_descs) {
         if (nir->num_inputs > dxvk_fs_varying_descs)
            mesa_loge("panvk: FS has %u inputs, %u varying descriptors "
                      "reserved", nir->num_inputs, dxvk_fs_varying_descs);
         shader->desc_info.fs_varying_attr_desc_count =
            MAX2(nir->num_inputs, dxvk_fs_varying_descs);
      }
#endif

      break;
   }

   case MESA_SHADER_COMPUTE: {
      struct panvk_shader_variant *variant =
         (struct panvk_shader_variant *)panvk_shader_only_variant(shader);

      nir_shader *nir = info->nir;

      panvk_lower_nir(dev, nir, info->set_layout_count, info->set_layouts,
                      info->robustness, state, &shader->desc_info);
      variant->own_bin = true;

      result = panvk_compile_nir(dev, nir, info->internal_flags,
                                 &inputs, state, noperspective_varyings,
                                 &shader->desc_info, variant);
      if (result != VK_SUCCESS) {
         panvk_shader_destroy(&dev->vk, &shader->vk, pAllocator);
         return result;
      }
      break;
   }

   default:
      UNREACHABLE("Unknown shader stage");
   }

   panvk_shader_foreach_variant(shader, variant) {
      result = panvk_shader_upload(dev, variant, pAllocator);
      if (result != VK_SUCCESS) {
         panvk_shader_destroy(&dev->vk, &shader->vk, pAllocator);
         return result;
      }
   }

   *shader_out = &shader->vk;

   return result;
}

VkResult
panvk_per_arch(create_shader_from_binary)(struct panvk_device *dev,
                                          const struct pan_shader_info *info,
                                          struct pan_compute_dim local_size,
                                          const void *bin_ptr, size_t bin_size,
                                          struct panvk_shader **shader_out)
{
   struct panvk_shader *shader;
   VkResult result;

   size_t size =
      sizeof(struct panvk_shader) + sizeof(struct panvk_shader_variant) *
                                       panvk_shader_num_variants(info->stage);
   shader = vk_shader_zalloc(&dev->vk, &panvk_shader_ops, info->stage,
                             &dev->vk.alloc, size);
   if (shader == NULL)
      return panvk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   assert(panvk_shader_num_variants(info->stage) == 1);

   struct panvk_shader_variant *variant = &shader->variants[0];
   variant->info = *info;
   variant->cs.local_size = local_size;
   variant->bin_ptr = bin_ptr;
   variant->bin_size = bin_size;
   variant->own_bin = false;
   variant->nir_str = NULL;
   variant->asm_str = NULL;

   result = panvk_shader_upload(dev, variant, &dev->vk.alloc);

   if (result != VK_SUCCESS) {
      panvk_shader_destroy(&dev->vk, &shader->vk, &dev->vk.alloc);
      return result;
   }

   *shader_out = shader;

   return result;
}

static VkResult
compile_shaders(struct vk_device *vk_dev, uint32_t shader_count,
                struct vk_shader_compile_info *infos,
                const struct vk_graphics_pipeline_state *state,
                const struct vk_features *enabled_features,
                const VkAllocationCallbacks *pAllocator,
                struct vk_shader **shaders_out)
{
   struct panvk_device *dev = to_panvk_device(vk_dev);
   bool use_static_noperspective = false;
   uint32_t noperspective_varyings = 0;
   VkResult result;
   int32_t i;

   /* If we are linking VS and FS, we can use the static interpolation
    * qualifiers from the FS in the VS.  Vulkan runtime passes us shaders in
    * stage order, so the FS will always be last if it exists.
    */
   if (infos[shader_count - 1].nir->info.stage == MESA_SHADER_FRAGMENT) {
      nir_shader *nir = infos[shader_count - 1].nir;
      noperspective_varyings = pan_nir_collect_noperspective_varyings_fs(nir);
      use_static_noperspective = true;
   }

   /* Vulkan runtime passes us shaders in stage order */
   for (i = 0; i < shader_count; i++) {
      const uint32_t *noperspective_varyings_ptr =
         use_static_noperspective ? &noperspective_varyings : NULL;

      /* For fragment shaders, Look at the previous stage to see if we can
       * find a varying layout we can use instead of making up our own.
       */
      const struct pan_varying_layout *vs_varying_layout = NULL;
      if (infos[i].stage == MESA_SHADER_FRAGMENT && i > 0 &&
          infos[i - 1].next_stage_mask == VK_SHADER_STAGE_FRAGMENT_BIT) {
         struct panvk_shader *prev_shader =
            container_of(shaders_out[i - 1], struct panvk_shader, vk);

         /* The last geometry stage before the FS will always have a HW vertex
          * shader variant.
          */
         panvk_shader_foreach_variant(prev_shader, variant) {
            if (variant->info.stage == MESA_SHADER_VERTEX) {
               vs_varying_layout = &variant->info.varyings.formats;
               pan_varying_layout_require_layout(vs_varying_layout);
               break;
            }
         }
      }

      /* LOCAL (Valkyrie, RP4-93): a GS behind a TES reads gl_PrimitiveIDIn
       * from the TES (the patch ID, see poly_nir_lower_tes()). */
      if (infos[i].stage == MESA_SHADER_GEOMETRY && i > 0 &&
          infos[i - 1].stage == MESA_SHADER_TESS_EVAL)
         infos[i].nir->info.prev_stage = MESA_SHADER_TESS_EVAL;

      result = panvk_compile_shader(dev, &infos[i], state, vs_varying_layout,
                                    noperspective_varyings_ptr, pAllocator,
                                    &shaders_out[i]);

      if (result != VK_SUCCESS)
         goto err_cleanup;

      /* Clean up NIR for the current shader */
      ralloc_free(infos[i].nir);
   }

   /* TODO: If we get multiple shaders here, we can perform part of the link
    * logic at compile time. */

   return VK_SUCCESS;

err_cleanup:
   /* Clean up all the shaders before this point */
   for (int32_t j = 0; j < i; j++)
      panvk_shader_destroy(&dev->vk, shaders_out[j], pAllocator);

   /* Clean up all the NIR from this point */
   for (int32_t j = i; j < shader_count; j++)
      ralloc_free(infos[j].nir);

   /* Memset the output array */
   memset(shaders_out, 0, shader_count * sizeof(*shaders_out));

   return result;
}

static simple_mtx_t compiler_mutex = SIMPLE_MTX_INITIALIZER;

void
panvk_per_arch(compiler_lock)(void)
{
   if (pan_will_dump_shaders(PAN_ARCH) || PANVK_DEBUG(NIR))
      simple_mtx_lock(&compiler_mutex);
}

void
panvk_per_arch(compiler_unlock)(void)
{
   if (pan_will_dump_shaders(PAN_ARCH) || PANVK_DEBUG(NIR))
      simple_mtx_unlock(&compiler_mutex);
}

static VkResult
panvk_compile_shaders(struct vk_device *vk_dev, uint32_t shader_count,
                      struct vk_shader_compile_info *infos,
                      const struct vk_graphics_pipeline_state *state,
                      const struct vk_features *enabled_features,
                      const VkAllocationCallbacks *pAllocator,
                      struct vk_shader **shaders_out)
{
   panvk_per_arch(compiler_lock)();

   VkResult result = compile_shaders(vk_dev, shader_count, infos, state,
                                     enabled_features, pAllocator,
                                     shaders_out);

   panvk_per_arch(compiler_unlock)();

   return result;
}


/* LOCAL (Valkyrie, RP4-71): transform feedback without an application GS =
 * libpoly's passthrough GS (as Honeykrisp's hk_handle_passthrough_gs()),
 * whose rasterization variant writes the VS's hardware varying layout. */
#if PAN_ARCH == 9
/* LOCAL (Valkyrie, RP4-90): Vulkan applies depth bias to polygons drawn as
 * lines or points too, Mali only biases triangles. The polygon mode GS
 * computes the bias of its triangle (constant * r + slope * max(|dz/dx|,
 * |dz/dy|) in window space, clamped) and moves every emitted vertex by it. */
static void
panvk_polymode_depth_bias(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *scale = load_sysval(&b, graphics, 32, viewport.scale);
   nir_def *k = load_sysval(&b, graphics, 32, vs.db_constant);
   nir_def *rr = load_sysval(&b, graphics, 32, vs.db_r);
   nir_def *slope = load_sysval(&b, graphics, 32, vs.db_slope);
   nir_def *clamp = load_sysval(&b, graphics, 32, vs.db_clamp);

   nir_io_semantics psem = {.location = VARYING_SLOT_POS, .num_slots = 1};
   nir_def *w[3];
   for (unsigned v = 0; v < 3; v++) {
      nir_def *p = nir_load_per_vertex_input(&b, 4, 32, nir_imm_int(&b, v),
                                             nir_imm_int(&b, 0),
                                             .io_semantics = psem,
                                             .dest_type = nir_type_float32);
      nir_def *ndc = nir_fdiv(&b, nir_trim_vector(&b, p, 3),
                              nir_channel(&b, p, 3));
      w[v] = nir_fmul(&b, ndc, scale); /* window space minus the offsets */
   }
   nir_def *e1 = nir_fsub(&b, w[1], w[0]), *e2 = nir_fsub(&b, w[2], w[0]);
   nir_def *n = nir_cross3(&b, e1, e2);
   nir_def *nz = nir_channel(&b, n, 2);
   nir_def *m = nir_fdiv(&b,
                         nir_fmax(&b, nir_fabs(&b, nir_channel(&b, n, 0)),
                                  nir_fabs(&b, nir_channel(&b, n, 1))),
                         nir_fabs(&b, nz));
   m = nir_bcsel(&b, nir_feq_imm(&b, nz, 0.0), nir_imm_float(&b, 0.0), m);

   /* Float depth: r = 2^(exponent of the largest |z| - 23); the offsets
    * matter here, so use z + offset.z. */
   nir_def *oz = nir_channel(&b, load_sysval(&b, graphics, 32, viewport.offset), 2);
   nir_def *zmax = nir_imm_float(&b, 0.0);
   for (unsigned v = 0; v < 3; v++)
      zmax = nir_fmax(&b, zmax,
                      nir_fabs(&b, nir_fadd(&b, nir_channel(&b, w[v], 2), oz)));
   nir_def *rf = nir_ldexp(&b, nir_imm_float(&b, 1.0),
                           nir_iadd_imm(&b, nir_frexp_exp(&b, zmax), -24));
   nir_def *r = nir_bcsel(&b, nir_feq_imm(&b, rr, 0.0), rf, rr);

   nir_def *bias = nir_ffma(&b, k, r, nir_fmul(&b, slope, m));
   bias = nir_bcsel(&b, nir_flt_imm(&b, clamp, 0.0), nir_fmax(&b, bias, clamp),
                    nir_bcsel(&b, nir_fgt_imm(&b, clamp, 0.0),
                              nir_fmin(&b, bias, clamp), bias));
   /* Clip space: z += bias * w / scale.z. */
   nir_def *sz = nir_channel(&b, scale, 2);
   nir_def *dz_per_w = nir_bcsel(&b, nir_feq_imm(&b, sz, 0.0),
                                 nir_imm_float(&b, 0.0), nir_fdiv(&b, bias, sz));

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_output ||
             nir_intrinsic_io_semantics(intr).location != VARYING_SLOT_POS)
            continue;
         /* poly_nir_passthrough_gs() stores the position one component at
          * a time, each a channel of the vertex's input load: z is
          * component 2, w comes from the same load. */
         const unsigned c = nir_intrinsic_component(intr);
         nir_def *v = intr->src[0].ssa;
         if (c + v->num_components <= 2 || c > 2)
            continue;
         nir_def *pos = NULL;
         if (v->num_components == 4 && c == 0) {
            pos = v;
         } else if (v->num_components == 1 && c == 2 &&
                    nir_def_instr(v)->type == nir_instr_type_alu) {
            nir_alu_instr *mov = nir_def_as_alu(v);
            if (mov->op == nir_op_mov &&
                mov->src[0].src.ssa->num_components == 4)
               pos = mov->src[0].src.ssa;
         }
         assert(pos && "polygon mode GS: unexpected position store");
         if (!pos)
            continue;
         b.cursor = nir_before_instr(instr);
         nir_def *z = nir_ffma(&b, dz_per_w, nir_channel(&b, pos, 3),
                               nir_channel(&b, pos, 2));
         nir_src_rewrite(&intr->src[0],
                         v->num_components == 4
                            ? nir_vector_insert_imm(&b, v, z, 2) : z);
      }
   }
   nir_progress(true, impl, nir_metadata_control_flow);
}
#endif

/* Builds a passthrough GS for vs into *slot (under vs->xfb.lock). xfb: carry
 * the VS's transform feedback; polygon_mode/cull_det: see
 * poly_passthrough_gs_key. */
static struct panvk_shader *
panvk_build_passthrough_gs(struct panvk_device *dev, struct panvk_shader *vs,
                           enum mesa_prim prim, bool xfb, uint8_t polygon_mode,
                           uint8_t cull_det, struct panvk_shader **slot)
{
   struct panvk_shader *gs = p_atomic_read(slot);
   if (gs)
      return gs;

   simple_mtx_lock(&vs->xfb.lock);
   gs = *slot;
   if (gs) {
      simple_mtx_unlock(&vs->xfb.lock);
      return gs;
   }

   const struct panvk_shader_variant *sw = &vs->variants[PANVK_VS_VARIANT_SW];
   const struct panvk_shader_variant *hw = &vs->variants[PANVK_VS_VARIANT_HW];
   const uint16_t xfb_outputs = xfb ? vs->xfb.info->output_count : 0;
   const size_t key_size = poly_passthrough_gs_key_size(xfb_outputs);
   struct poly_passthrough_gs_key *key = calloc(1, key_size);
   if (!key) {
      simple_mtx_unlock(&vs->xfb.lock);
      return NULL;
   }

   key->prim = prim;
   key->polygon_mode = polygon_mode;
   key->cull_det = cull_det;
   key->outputs = sw->info.outputs_written;
   for (uint32_t i = 0; i < NUM_TOTAL_VARYING_SLOTS; i++) {
      unsigned num_comps = 0;
      switch (i) {
      case VARYING_SLOT_TESS_LEVEL_OUTER:
      case VARYING_SLOT_TESS_LEVEL_INNER:
      case VARYING_SLOT_BOUNDING_BOX1:
         num_comps = 4;
         break;
      default:
         num_comps = nir_slot_num_components(i, MESA_SHADER_VERTEX);
         break;
      }
      key->output_components[i] = num_comps ?: 4;
      /* The SW VS stores 32-bit words; the rasterization variant converts
       * to the HW layout's types (panvk_nir_remap_outputs_to_layout()). */
      key->output_types[i] = nir_type_uint32;
   }
   /* LOCAL (Valkyrie, RP4-90): the passthrough GS copies the merged
    * clip/cull array with these sizes; 0 made it copy 2^32 - 4 components. */
   key->clip_distance_array_size = vs->xfb.clip_n;
   key->cull_distance_array_size = vs->xfb.cull_n;
   if (xfb) {
      typed_memcpy(key->xfb_stride, vs->xfb.stride,
                   ARRAY_SIZE(key->xfb_stride));
      memcpy(&key->xfb_info, vs->xfb.info, nir_xfb_info_size(xfb_outputs));
   }

   const nir_shader_compiler_options *options =
      pan_get_nir_shader_compiler_options(PAN_ARCH, MESA_SHADER_GEOMETRY,
                                          false);
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_GEOMETRY,
                                                  options,
                                                  polygon_mode ? "polygon mode passthrough"
                                                               : "xfb passthrough");
   /* Stands in for an application GS: compile it like one (Kraid choice,
    * IDVS point size handling, debug dumps). */
   b.shader->info.internal = false;
   poly_nir_passthrough_gs(&b, key);
   free(key);
#if PAN_ARCH == 9
   if (polygon_mode)
      panvk_polymode_depth_bias(b.shader);
#endif

   const struct vk_pipeline_robustness_state rs = {
      .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT,
      .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .vertex_inputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
   };
   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_GEOMETRY,
      .next_stage_mask = VK_SHADER_STAGE_FRAGMENT_BIT,
      .nir = b.shader,
      .robustness = &rs,
   };

   const struct pan_varying_layout *layout = &hw->info.varyings.formats;
   pan_varying_layout_require_layout(layout);

   struct vk_shader *out = NULL;
   panvk_per_arch(compiler_lock)();
   VkResult result = panvk_compile_shader(dev, &info, NULL, layout, NULL,
                                          &dev->vk.alloc, &out);
   panvk_per_arch(compiler_unlock)();
   /* panvk_compile_shader() frees nothing of the NIR on success. */
   ralloc_free(b.shader);

   if (result == VK_SUCCESS) {
      gs = container_of(out, struct panvk_shader, vk);
      p_atomic_set(slot, gs);
   }

   simple_mtx_unlock(&vs->xfb.lock);
   return gs;
}

struct panvk_shader *
panvk_per_arch(xfb_passthrough_gs)(struct panvk_device *dev,
                                   struct panvk_shader *vs, enum mesa_prim prim)
{
   assert((vs->vk.stage == MESA_SHADER_VERTEX ||
           vs->vk.stage == MESA_SHADER_TESS_EVAL) && vs->xfb.info);
   assert(prim < ARRAY_SIZE(vs->xfb.passthrough));
   return panvk_build_passthrough_gs(dev, vs, prim, true, 0, 0,
                                     &vs->xfb.passthrough[prim]);
}

/* LOCAL (Valkyrie, RP4-90): fillModeNonSolid. Triangles drawn as lines
 * (polygon_mode 1) or points (2) through a passthrough GS that also does the
 * face culling (cull_det, see poly_passthrough_gs_key). Needs the SW VS. */
struct panvk_shader *
panvk_per_arch(polymode_passthrough_gs)(struct panvk_device *dev,
                                        struct panvk_shader *vs,
                                        uint8_t polygon_mode, uint8_t cull_det)
{
   assert(vs->vk.stage == MESA_SHADER_VERTEX ||
          vs->vk.stage == MESA_SHADER_TESS_EVAL);
   assert(polygon_mode >= 1 && polygon_mode <= 2 && cull_det < 4);
   return panvk_build_passthrough_gs(
      dev, vs, MESA_PRIM_TRIANGLES, false, polygon_mode, cull_det,
      &vs->xfb.polymode[polygon_mode - 1][cull_det]);
}

static VkResult
shader_desc_info_deserialize(struct panvk_device *dev,
                             struct blob_reader *blob,
                             struct panvk_shader *shader)
{
   shader->desc_info.used_set_mask = blob_read_uint32(blob);

#if PAN_ARCH < 9
   shader->desc_info.dyn_ubos.count = blob_read_uint32(blob);
   if (shader->desc_info.dyn_ubos.count >
       ARRAY_SIZE(shader->desc_info.dyn_ubos.map))
      return panvk_error(shader, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
   blob_copy_bytes(blob, shader->desc_info.dyn_ubos.map,
                   sizeof(*shader->desc_info.dyn_ubos.map) *
                      shader->desc_info.dyn_ubos.count);
   shader->desc_info.dyn_ssbos.count = blob_read_uint32(blob);
   if (shader->desc_info.dyn_ssbos.count >
       ARRAY_SIZE(shader->desc_info.dyn_ssbos.map))
      return panvk_error(shader, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
   blob_copy_bytes(blob, shader->desc_info.dyn_ssbos.map,
                   sizeof(*shader->desc_info.dyn_ssbos.map) *
                      shader->desc_info.dyn_ssbos.count);

   uint32_t others_count = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(shader->desc_info.others.count); i++) {
      shader->desc_info.others.count[i] = blob_read_uint32(blob);
      if (shader->desc_info.others.count[i] > UINT32_MAX - others_count)
         return panvk_error(shader, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
      others_count += shader->desc_info.others.count[i];
   }

   if (others_count) {
      struct panvk_pool_alloc_info alloc_info = {
         .size = others_count * sizeof(uint32_t),
         .alignment = sizeof(uint32_t),
      };
      shader->desc_info.others.map =
         panvk_pool_alloc_mem(&dev->mempools.rw, alloc_info);
      if (!panvk_priv_mem_check_alloc(shader->desc_info.others.map))
         return panvk_error(shader, VK_ERROR_OUT_OF_DEVICE_MEMORY);

      panvk_priv_mem_write_array(shader->desc_info.others.map, 0, uint32_t,
                                 others_count, copy_table) {
         blob_copy_bytes(blob, copy_table, others_count * sizeof(*copy_table));
      }
   }
#else
   shader->desc_info.dyn_bufs.count = blob_read_uint32(blob);
   if (shader->desc_info.dyn_bufs.count >
       ARRAY_SIZE(shader->desc_info.dyn_bufs.map))
      return panvk_error(shader, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
   blob_copy_bytes(blob, shader->desc_info.dyn_bufs.map,
                   sizeof(*shader->desc_info.dyn_bufs.map) *
                      shader->desc_info.dyn_bufs.count);
   shader->desc_info.fs_varying_attr_desc_count = blob_read_uint32(blob);
#endif

   return VK_SUCCESS;
}

static VkResult
panvk_deserialize_shader_variant(struct vk_device *vk_dev,
                                 struct blob_reader *blob,
                                 const VkAllocationCallbacks *pAllocator,
                                 struct panvk_shader_variant *shader)
{
   struct panvk_device *device = to_panvk_device(vk_dev);
   struct pan_shader_info info;
   VkResult result;

   blob_copy_bytes(blob, &info, sizeof(info));
   if (blob->overrun)
      return panvk_error(device, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   shader->info = info;
   blob_copy_bytes(blob, &shader->fau, sizeof(shader->fau));

   switch (shader->info.stage) {
   case MESA_SHADER_COMPUTE:
   case MESA_SHADER_KERNEL:
      blob_copy_bytes(blob, &shader->cs.local_size,
                      sizeof(shader->cs.local_size));
      break;

   case MESA_SHADER_FRAGMENT:
      shader->fs.earlyzs_lut = pan_earlyzs_analyze(&shader->info, PAN_ARCH);
      panvk_fs_noclip_earlyzs(shader);
      blob_copy_bytes(blob, &shader->fs.clip_only_discard,
                      sizeof(shader->fs.clip_only_discard));
      blob_copy_bytes(blob, &shader->fs.input_attachment_read,
                      sizeof(shader->fs.input_attachment_read));
      blob_copy_bytes(blob, &shader->fs.tile_image_color_read,
                      sizeof(shader->fs.tile_image_color_read));
      blob_copy_bytes(blob, &shader->fs.tile_image_z_read,
                      sizeof(shader->fs.tile_image_z_read));
      blob_copy_bytes(blob, &shader->fs.tile_image_s_read,
                      sizeof(shader->fs.tile_image_s_read));
      break;

   default:
      break;
   }

   shader->bin_size = blob_read_uint32(blob);

   if (blob->overrun)
      return panvk_error(device, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   shader->bin_ptr = malloc(shader->bin_size);
   if (shader->bin_ptr == NULL)
      return panvk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   shader->own_bin = true;
   blob_copy_bytes(blob, (void *)shader->bin_ptr, shader->bin_size);

#if PAN_ARCH < 9
   shader->data_size = blob_read_uint32(blob);

   if (shader->data_size) {
      shader->data_ptr = malloc(shader->data_size);

      if (shader->data_ptr == NULL)
         return panvk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

      blob_copy_bytes(blob, (void *)shader->data_ptr, shader->data_size);
   }
#endif

   uint32_t nir_str_size = blob_read_uint32(blob);
   uint32_t asm_str_size = blob_read_uint32(blob);
   const char *nir_str = blob_read_bytes(blob, nir_str_size);
   const char *asm_str = blob_read_bytes(blob, asm_str_size);

   if (blob->overrun)
      return panvk_error(device, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   if (nir_str_size > 0) {
      shader->nir_str = ralloc_strndup(NULL, nir_str, nir_str_size);
      if (shader->nir_str == NULL)
         return panvk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   if (asm_str_size > 0) {
      shader->asm_str = strndup(asm_str, asm_str_size);
      if (shader->asm_str == NULL)
         return panvk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   result = panvk_shader_upload(device, shader, pAllocator);

   if (result != VK_SUCCESS)
      return result;

   return result;
}

static VkResult
panvk_deserialize_shader(struct vk_device *vk_dev, struct blob_reader *blob,
                         uint32_t binary_version,
                         const VkAllocationCallbacks *pAllocator,
                         struct vk_shader **shader_out)
{
   struct panvk_device *device = to_panvk_device(vk_dev);
   struct panvk_shader *shader;
   VkResult result;

   mesa_shader_stage stage = blob_read_uint8(blob);
   if (blob->overrun)
      return vk_error(device, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);

   size_t size =
      sizeof(struct panvk_shader) +
      sizeof(struct panvk_shader_variant) * panvk_shader_num_variants(stage);
   shader =
      vk_shader_zalloc(vk_dev, &panvk_shader_ops, stage, pAllocator, size);
   if (shader == NULL)
      return panvk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   result = shader_desc_info_deserialize(device, blob, shader);
   if (result != VK_SUCCESS) {
      panvk_shader_destroy(vk_dev, &shader->vk, pAllocator);
      return result;
   }

   if (shader->vk.stage == MESA_SHADER_GEOMETRY) {
      blob_copy_bytes(blob, &shader->gs_info, sizeof(shader->gs_info));
      if (blob->overrun)
         return vk_error(device, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
   }

   /* LOCAL (Valkyrie, RP4-93) */
   if (shader->vk.stage == MESA_SHADER_TESS_CTRL ||
       shader->vk.stage == MESA_SHADER_TESS_EVAL) {
      blob_copy_bytes(blob, &shader->tess_info, sizeof(shader->tess_info));
      blob_copy_bytes(blob, &shader->tcs, sizeof(shader->tcs));
      if (blob->overrun) {
         panvk_shader_destroy(vk_dev, &shader->vk, pAllocator);
         return vk_error(device, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
      }
   }

   /* LOCAL (Valkyrie, RP4-71, RP4-93) */
   if (shader->vk.stage == MESA_SHADER_VERTEX ||
       shader->vk.stage == MESA_SHADER_TESS_EVAL) {
      uint32_t n = blob_read_uint32(blob);
      /* LOCAL (Valkyrie, RP4-90): sizes for any passthrough GS. */
      shader->xfb.clip_n = blob_read_uint8(blob);
      shader->xfb.cull_n = blob_read_uint8(blob);
      if (n) {
         if (n > NIR_MAX_XFB_BUFFERS * 128) {
            panvk_shader_destroy(vk_dev, &shader->vk, pAllocator);
            return vk_error(device, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
         }
         blob_copy_bytes(blob, shader->xfb.stride, sizeof(shader->xfb.stride));
         shader->xfb.info = malloc(nir_xfb_info_size(n));
         if (!shader->xfb.info) {
            panvk_shader_destroy(vk_dev, &shader->vk, pAllocator);
            return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         }
         blob_copy_bytes(blob, shader->xfb.info, nir_xfb_info_size(n));
      }
      if (blob->overrun) {
         panvk_shader_destroy(vk_dev, &shader->vk, pAllocator);
         return vk_error(device, VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT);
      }
   }

   panvk_shader_foreach_variant(shader, variant) {
      result = panvk_deserialize_shader_variant(vk_dev, blob, pAllocator,
                                                variant);
      if (result != VK_SUCCESS) {
         panvk_shader_destroy(vk_dev, &shader->vk, pAllocator);
         return result;
      }
   }

   *shader_out = &shader->vk;

   return VK_SUCCESS;
}

static void
shader_desc_info_serialize(struct blob *blob,
                           const struct panvk_shader *shader)
{
   blob_write_uint32(blob, shader->desc_info.used_set_mask);

#if PAN_ARCH < 9
   blob_write_uint32(blob, shader->desc_info.dyn_ubos.count);
   blob_write_bytes(blob, shader->desc_info.dyn_ubos.map,
                    sizeof(*shader->desc_info.dyn_ubos.map) *
                       shader->desc_info.dyn_ubos.count);
   blob_write_uint32(blob, shader->desc_info.dyn_ssbos.count);
   blob_write_bytes(blob, shader->desc_info.dyn_ssbos.map,
                    sizeof(*shader->desc_info.dyn_ssbos.map) *
                       shader->desc_info.dyn_ssbos.count);

   unsigned others_count = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(shader->desc_info.others.count); i++) {
      blob_write_uint32(blob, shader->desc_info.others.count[i]);
      others_count += shader->desc_info.others.count[i];
   }

   /* No need to wrap this one in panvk_priv_mem_readback(), because the
    * GPU is not supposed to touch it. */
   blob_write_bytes(blob,
                    panvk_priv_mem_host_addr(shader->desc_info.others.map),
                    sizeof(uint32_t) * others_count);
#else
   blob_write_uint32(blob, shader->desc_info.dyn_bufs.count);
   blob_write_bytes(blob, shader->desc_info.dyn_bufs.map,
                    sizeof(*shader->desc_info.dyn_bufs.map) *
                       shader->desc_info.dyn_bufs.count);
   blob_write_uint32(blob, shader->desc_info.fs_varying_attr_desc_count);
#endif
}

static bool
panvk_shader_serialize_variant(struct vk_device *vk_dev,
                               const struct panvk_shader_variant *shader,
                               struct blob *blob)
{
   blob_write_bytes(blob, &shader->info, sizeof(shader->info));
   blob_write_bytes(blob, &shader->fau, sizeof(shader->fau));

   switch (shader->info.stage) {
   case MESA_SHADER_COMPUTE:
   case MESA_SHADER_KERNEL:
      blob_write_bytes(blob, &shader->cs.local_size,
                       sizeof(shader->cs.local_size));
      break;

   case MESA_SHADER_FRAGMENT:
      blob_write_bytes(blob, &shader->fs.clip_only_discard,
                       sizeof(shader->fs.clip_only_discard));
      blob_write_bytes(blob, &shader->fs.input_attachment_read,
                       sizeof(shader->fs.input_attachment_read));
      blob_write_bytes(blob, &shader->fs.tile_image_color_read,
                       sizeof(shader->fs.tile_image_color_read));
      blob_write_bytes(blob, &shader->fs.tile_image_z_read,
                       sizeof(shader->fs.tile_image_z_read));
      blob_write_bytes(blob, &shader->fs.tile_image_s_read,
                       sizeof(shader->fs.tile_image_s_read));
      break;

   default:
      break;
   }

   blob_write_uint32(blob, shader->bin_size);
   blob_write_bytes(blob, shader->bin_ptr, shader->bin_size);

#if PAN_ARCH < 9
   blob_write_uint32(blob, shader->data_size);
   blob_write_bytes(blob, shader->data_ptr, shader->data_size);
#endif

   /* Include the terminating NULL in the serialization */
   uint32_t nir_str_size = shader->nir_str ? strlen(shader->nir_str) + 1 : 0;
   uint32_t asm_str_size = shader->asm_str ? strlen(shader->asm_str) + 1 : 0;
   blob_write_uint32(blob, nir_str_size);
   blob_write_uint32(blob, asm_str_size);
   blob_write_bytes(blob, shader->nir_str, nir_str_size);
   blob_write_bytes(blob, shader->asm_str, asm_str_size);

   return !blob->out_of_memory;
}

static bool
panvk_shader_serialize(struct vk_device *vk_dev,
                       const struct vk_shader *vk_shader, struct blob *blob)
{
   struct panvk_shader *shader =
      container_of(vk_shader, struct panvk_shader, vk);

   blob_write_uint8(blob, vk_shader->stage);

   shader_desc_info_serialize(blob, shader);

   if (shader->vk.stage == MESA_SHADER_GEOMETRY)
      blob_write_bytes(blob, &shader->gs_info, sizeof(shader->gs_info));

   /* LOCAL (Valkyrie, RP4-93) */
   if (shader->vk.stage == MESA_SHADER_TESS_CTRL ||
       shader->vk.stage == MESA_SHADER_TESS_EVAL) {
      blob_write_bytes(blob, &shader->tess_info, sizeof(shader->tess_info));
      blob_write_bytes(blob, &shader->tcs, sizeof(shader->tcs));
   }

   /* LOCAL (Valkyrie, RP4-71, RP4-93) */
   if (shader->vk.stage == MESA_SHADER_VERTEX ||
       shader->vk.stage == MESA_SHADER_TESS_EVAL) {
      uint32_t n = shader->xfb.info ? shader->xfb.info->output_count : 0;
      blob_write_uint32(blob, n);
      blob_write_uint8(blob, shader->xfb.clip_n);
      blob_write_uint8(blob, shader->xfb.cull_n);
      if (n) {
         blob_write_bytes(blob, shader->xfb.stride, sizeof(shader->xfb.stride));
         blob_write_bytes(blob, shader->xfb.info, nir_xfb_info_size(n));
      }
   }

   panvk_shader_foreach_variant(shader, variant) {
      panvk_shader_serialize_variant(vk_dev, variant, blob);
   }

   return !blob->out_of_memory;
}

static VkResult
panvk_shader_get_executable_properties(
   UNUSED struct vk_device *device, const struct vk_shader *vk_shader,
   uint32_t *executable_count, VkPipelineExecutablePropertiesKHR *properties)
{
   struct panvk_shader *shader =
      container_of(vk_shader, struct panvk_shader, vk);

   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutablePropertiesKHR, out, properties,
                          executable_count);

   panvk_shader_foreach_variant(shader, variant) {
      /* Ignore absent variants */
      if (variant->bin_size == 0)
         continue;

      const char *variant_name = panvk_shader_variant_name(shader, variant);
      const char *stage_name = _mesa_shader_stage_to_string(shader->vk.stage);

      vk_outarray_append_typed(VkPipelineExecutablePropertiesKHR, &out, props)
      {
         props->stages = mesa_to_vk_shader_stage(shader->vk.stage);
         props->subgroupSize = pan_subgroup_size(PAN_ARCH);

         if (variant_name != NULL) {
            VK_PRINT_STR(props->name, "%s %s", variant_name, stage_name);
            VK_PRINT_STR(props->description, "%s %s shader", variant_name,
                         stage_name);
         } else {
            VK_COPY_STR(props->name, stage_name);
            VK_PRINT_STR(props->description, "%s shader", stage_name);
         }
      }

      if (variant->info.stage == MESA_SHADER_VERTEX &&
          variant->info.vs.secondary_offset) {
         vk_outarray_append_typed(VkPipelineExecutablePropertiesKHR, &out,
                                  props)
         {
            props->stages = mesa_to_vk_shader_stage(shader->vk.stage);
            props->subgroupSize = pan_subgroup_size(PAN_ARCH);

            if (variant_name != NULL) {
               VK_PRINT_STR(props->name, "%s %s varying", variant_name,
                            stage_name);
               VK_PRINT_STR(props->description, "%s %s varying shader",
                            variant_name, stage_name);
            } else {
               VK_PRINT_STR(props->name, "%s varying", stage_name);
               VK_PRINT_STR(props->description, "%s varying shader",
                            stage_name);
            }
         }
      }
   }

   return vk_outarray_status(&out);
}

static const struct panvk_shader_variant *
get_variant_from_executable_index(struct panvk_shader *shader,
                                  uint32_t executable_index,
                                  bool *idvs_varying)
{
   *idvs_varying = false;
   uint32_t i = 0;

   panvk_shader_foreach_variant(shader, variant) {
      /* Ignore absent variants */
      if (variant->bin_size == 0)
         continue;

      if (i == executable_index)
         return variant;

      i++;

      /* VS variants that have a separate IDVS varying shader get two indices,
       * the first for the position shader and the second for the varying
       * shader
       */
      if (variant->info.stage == MESA_SHADER_VERTEX &&
          variant->info.vs.secondary_offset) {
         if (i == executable_index) {
            *idvs_varying = true;
            return variant;
         }

         i++;
      }
   }

   return NULL;
}

static VkResult
panvk_shader_get_executable_statistics(
   UNUSED struct vk_device *device, const struct vk_shader *vk_shader,
   uint32_t executable_index, uint32_t *statistic_count,
   VkPipelineExecutableStatisticKHR *statistics)
{
   struct panvk_shader *shader =
      container_of(vk_shader, struct panvk_shader, vk);

   bool needs_vary = false;

   const struct panvk_shader_variant *variant =
      get_variant_from_executable_index(shader, executable_index, &needs_vary);
   assert(variant != NULL);

   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutableStatisticKHR, out, statistics,
                          statistic_count);

   const struct pan_stats *stats =
      needs_vary ? &variant->info.stats_idvs_varying : &variant->info.stats;

   vk_add_pan_stats(out, stats);
   return vk_outarray_status(&out);
}

static bool
write_ir_text(VkPipelineExecutableInternalRepresentationKHR *ir,
              const char *data)
{
   ir->isText = VK_TRUE;

   size_t data_len = strlen(data) + 1;

   if (ir->pData == NULL) {
      ir->dataSize = data_len;
      return true;
   }

   strncpy(ir->pData, data, ir->dataSize);
   if (ir->dataSize < data_len)
      return false;

   ir->dataSize = data_len;
   return true;
}

static VkResult
panvk_shader_get_executable_internal_representations(
   UNUSED struct vk_device *device, const struct vk_shader *vk_shader,
   uint32_t executable_index, uint32_t *internal_representation_count,
   VkPipelineExecutableInternalRepresentationKHR *internal_representations)
{
   struct panvk_shader *shader =
      container_of(vk_shader, struct panvk_shader, vk);

   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutableInternalRepresentationKHR, out,
                          internal_representations,
                          internal_representation_count);

   bool needs_vary = false;

   const struct panvk_shader_variant *variant =
      get_variant_from_executable_index(shader, executable_index, &needs_vary);
   assert(variant != NULL);

   /* XXX: Varying shader assembly */
   if (needs_vary)
      return vk_outarray_status(&out);

   bool incomplete_text = false;

   if (variant->nir_str != NULL) {
      vk_outarray_append_typed(VkPipelineExecutableInternalRepresentationKHR,
                               &out, ir)
      {
         VK_COPY_STR(ir->name, "NIR shader");
         VK_COPY_STR(ir->description,
                     "NIR shader before sending to the back-end compiler");
         if (!write_ir_text(ir, variant->nir_str))
            incomplete_text = true;
      }
   }

   if (variant->asm_str != NULL) {
      vk_outarray_append_typed(VkPipelineExecutableInternalRepresentationKHR,
                               &out, ir)
      {
         VK_COPY_STR(ir->name, "Assembly");
         VK_COPY_STR(ir->description, "Final Assembly");
         if (!write_ir_text(ir, variant->asm_str))
            incomplete_text = true;
      }
   }

   return incomplete_text ? VK_INCOMPLETE : vk_outarray_status(&out);
}

#if PAN_ARCH < 9
static mali_pixel_format
get_varying_format(mesa_shader_stage stage, gl_varying_slot loc,
                   enum pipe_format pfmt)
{
   switch (loc) {
   case VARYING_SLOT_PNTC:
   case VARYING_SLOT_PSIZ:
#if PAN_ARCH <= 6
      return (MALI_R16F << 12) | pan_get_default_swizzle(1);
#else
      return (MALI_R16F << 12) | MALI_RGB_COMPONENT_ORDER_R000;
#endif
   case VARYING_SLOT_POS:
#if PAN_ARCH <= 6
      return (MALI_SNAP_4 << 12) | pan_get_default_swizzle(4);
#else
      return (MALI_SNAP_4 << 12) | MALI_RGB_COMPONENT_ORDER_RGBA;
#endif
   default:
      assert(pfmt != PIPE_FORMAT_NONE);
      return GENX(pan_format_from_pipe_format)(pfmt)->hw;
   }
}

static inline enum panvk_varying_buf_id
varying_buf_id(gl_varying_slot loc)
{
   switch (loc) {
   case VARYING_SLOT_POS:
      return PANVK_VARY_BUF_POSITION;
   case VARYING_SLOT_PSIZ:
      return PANVK_VARY_BUF_PSIZ;
   default:
      return PANVK_VARY_BUF_GENERAL;
   }
}

static mali_pixel_format
varying_format(gl_varying_slot loc, enum pipe_format pfmt)
{
   switch (loc) {
   case VARYING_SLOT_PNTC:
   case VARYING_SLOT_PSIZ:
#if PAN_ARCH <= 6
      return (MALI_R16F << 12) | pan_get_default_swizzle(1);
#else
      return (MALI_R16F << 12) | MALI_RGB_COMPONENT_ORDER_R000;
#endif
   case VARYING_SLOT_POS:
#if PAN_ARCH <= 6
      return (MALI_SNAP_4 << 12) | pan_get_default_swizzle(4);
#else
      return (MALI_SNAP_4 << 12) | MALI_RGB_COMPONENT_ORDER_RGBA;
#endif
   default:
      return GENX(pan_format_from_pipe_format)(pfmt)->hw;
   }
}

static VkResult
emit_varying_attrs(struct panvk_pool *desc_pool,
                   const struct pan_varying_layout *varyings,
                   const unsigned *bit_sizes, const unsigned *buf_offsets,
                   struct panvk_priv_mem *mem)
{
   const unsigned varying_count = varyings->count;
   if (!varying_count) {
      *mem = (struct panvk_priv_mem){0};
      return VK_SUCCESS;
   }

   *mem = panvk_pool_alloc_desc_array(desc_pool, varying_count, ATTRIBUTE);
   if (!panvk_priv_mem_check_alloc(*mem))
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   panvk_priv_mem_write_array(*mem, 0, struct mali_attribute_packed,
                              varying_count, attrs) {
      unsigned attr_idx = 0;

      for (unsigned i = 0; i < varying_count; i++) {
         pan_pack(&attrs[attr_idx++], ATTRIBUTE, cfg) {
            const struct pan_varying_slot *slot =
               pan_varying_layout_slot_at(varyings, i);
            if (!slot)
               continue;

            gl_varying_slot loc = slot->location;

            enum pipe_format pfmt = PIPE_FORMAT_NONE;
            bool is_hw = loc < VARYING_SLOT_VAR0;
            bool is_present = is_hw || bit_sizes[loc] != 0;

            if (is_present && !is_hw) {
               nir_alu_type base_type =
                  nir_alu_type_get_base_type(slot->alu_type);
               pfmt =
                  pan_varying_format(base_type | bit_sizes[loc], slot->ncomps);
            }

            if (!is_present) {
#if PAN_ARCH >= 7
               cfg.format =
                  (MALI_CONSTANT << 12) | MALI_RGB_COMPONENT_ORDER_0000;
#else
               cfg.format = (MALI_CONSTANT << 12) | PAN_V6_SWIZZLE(0, 0, 0, 0);
#endif
            } else {
               cfg.buffer_index = varying_buf_id(loc);
               cfg.offset = buf_offsets[loc];
               cfg.format = varying_format(loc, pfmt);
            }
            cfg.offset_enable = false;
         }
      }
   }

   return VK_SUCCESS;
}

VkResult
panvk_per_arch(link_shaders)(struct panvk_pool *desc_pool,
                             const struct panvk_shader_variant *vs,
                             const struct panvk_shader_variant *fs,
                             struct panvk_shader_link *link)
{
   unsigned buf_strides[PANVK_VARY_BUF_MAX] = {0};
   unsigned buf_offsets[VARYING_SLOT_MAX] = {0};
   unsigned buf_sizes[VARYING_SLOT_MAX] = {0};

   assert(vs && vs->info.stage == MESA_SHADER_VERTEX);
   assert(!fs || fs->info.stage == MESA_SHADER_FRAGMENT);
   const struct pan_varying_layout *vs_layout = &vs->info.varyings.formats;
   pan_varying_layout_require_layout(vs_layout);

   /* Handle the position and point size buffers explicitly, as they are
    * passed through separate buffer pointers to the tiler job.
    */
   const struct pan_varying_slot *vs_pos_slot =
      pan_varying_layout_find_slot(vs_layout, VARYING_SLOT_POS);
   const struct pan_varying_slot *vs_psiz_slot =
      pan_varying_layout_find_slot(vs_layout, VARYING_SLOT_PSIZ);

   if (vs_pos_slot) {
      buf_strides[PANVK_VARY_BUF_POSITION] = sizeof(uint32_t) * 4;
      buf_sizes[VARYING_SLOT_POS] =
         nir_alu_type_get_type_size(vs_pos_slot->alu_type);
   }
   if (vs_psiz_slot) {
      buf_strides[PANVK_VARY_BUF_PSIZ] = sizeof(uint16_t);
      buf_sizes[VARYING_SLOT_PSIZ] =
         nir_alu_type_get_type_size(vs_psiz_slot->alu_type);
   }
   buf_strides[PANVK_VARY_BUF_GENERAL] = vs_layout->generic_size_B;

   /* When no fragment shader is present we can just ignore all
    * generic varyings writes.
    */
   const uint32_t fs_var_count = fs ? fs->info.varyings.formats.count : 0;
   for (uint32_t i = 0; i < fs_var_count; i++) {
      const struct pan_varying_slot *fs_var =
         pan_varying_layout_slot_at(&fs->info.varyings.formats, i);
      if (!fs_var)
         continue;

      const gl_varying_slot pos = fs_var->location;
      /* Skip special varyings. */
      if (pos < VARYING_SLOT_VAR0)
         continue;

      /* Special buffers are handled explicitly before this loop, everything
       * else should be laid out in the general varying buffer.
       */
      assert(varying_buf_id(pos) == PANVK_VARY_BUF_GENERAL);

      const struct pan_varying_slot *vs_slot =
         pan_varying_layout_find_slot(vs_layout, fs_var->location);
      if (vs_slot) {
         buf_offsets[pos] = vs_slot->offset;
         buf_sizes[pos] = nir_alu_type_get_type_size(vs_slot->alu_type);
      }
   }

   panvk_shader_link_cleanup(link);
   VkResult result = emit_varying_attrs(desc_pool, vs_layout, buf_sizes,
                                        buf_offsets, &link->vs.attribs);
   if (result != VK_SUCCESS)
      return result;

   if (fs) {
      pan_varying_layout_require_format(&fs->info.varyings.formats);
      result = emit_varying_attrs(desc_pool, &fs->info.varyings.formats,
                                  buf_sizes, buf_offsets, &link->fs.attribs);
      if (result != VK_SUCCESS)
         return result;
   }

   memcpy(link->buf_strides, buf_strides, sizeof(link->buf_strides));
   return VK_SUCCESS;
}
#endif

static const struct vk_shader_ops panvk_shader_ops = {
   .destroy = panvk_shader_destroy,
   .serialize = panvk_shader_serialize,
   .get_executable_properties = panvk_shader_get_executable_properties,
   .get_executable_statistics = panvk_shader_get_executable_statistics,
   .get_executable_internal_representations =
      panvk_shader_get_executable_internal_representations,
};

static void
panvk_cmd_bind_shader(struct panvk_cmd_buffer *cmd, const mesa_shader_stage stage,
                      struct panvk_shader *shader)
{
   switch (stage) {
   case MESA_SHADER_COMPUTE:
      if (cmd->state.compute.shader != shader) {
         cmd->state.compute.shader = shader;
         compute_state_set_dirty(cmd, CS);
         compute_state_set_dirty(cmd, PUSH_UNIFORMS);
      }
      break;
   case MESA_SHADER_VERTEX:
      if (cmd->state.gfx.vs.shader != shader) {
         cmd->state.gfx.vs.shader = shader;
         gfx_state_set_dirty(cmd, VS);
         gfx_state_set_dirty(cmd, VS_PUSH_UNIFORMS);
      }
      break;
   case MESA_SHADER_TESS_CTRL:
      if (cmd->state.gfx.tcs.shader != shader) {
         cmd->state.gfx.tcs.shader = shader;
         gfx_state_set_dirty(cmd, TCS);
         gfx_state_set_dirty(cmd, TCS_PUSH_UNIFORMS);
      }
      break;
   case MESA_SHADER_TESS_EVAL:
      if (cmd->state.gfx.tes.shader != shader) {
         cmd->state.gfx.tes.shader = shader;
         gfx_state_set_dirty(cmd, TES);
         gfx_state_set_dirty(cmd, TES_PUSH_UNIFORMS);
      }
      break;
   case MESA_SHADER_GEOMETRY:
      if (cmd->state.gfx.gs.api_shader != shader ||
          cmd->state.gfx.gs.shader != shader) {
         cmd->state.gfx.gs.api_shader = shader;
         cmd->state.gfx.gs.shader = shader;
         gfx_state_set_dirty(cmd, GS);
         gfx_state_set_dirty(cmd, GS_PUSH_UNIFORMS);
      }
      break;
   case MESA_SHADER_FRAGMENT:
      if (cmd->state.gfx.fs.shader != shader) {
         cmd->state.gfx.fs.shader = shader;
         gfx_state_set_dirty(cmd, FS);
         gfx_state_set_dirty(cmd, FS_PUSH_UNIFORMS);
      }
      break;
   default:
      assert(!"Unsupported stage");
      break;
   }
}

static void
panvk_cmd_bind_shaders(struct vk_command_buffer *vk_cmd, uint32_t stage_count,
                       const mesa_shader_stage *stages,
                       struct vk_shader **const shaders)
{
   struct panvk_cmd_buffer *cmd =
      container_of(vk_cmd, struct panvk_cmd_buffer, vk);

   for (uint32_t i = 0; i < stage_count; i++) {
      struct panvk_shader *shader =
         container_of(shaders[i], struct panvk_shader, vk);

      panvk_cmd_bind_shader(cmd, stages[i], shader);
   }
}

const struct vk_device_shader_ops panvk_per_arch(device_shader_ops) = {
   .get_nir_options = panvk_get_nir_options,
   .get_spirv_options = panvk_get_spirv_options,
   .preprocess_nir = panvk_preprocess_nir,
   .hash_state = panvk_hash_state,
   .compile = panvk_compile_shaders,
   .deserialize = panvk_deserialize_shader,
   .cmd_set_dynamic_graphics_state = vk_cmd_set_dynamic_graphics_state,
   .cmd_bind_shaders = panvk_cmd_bind_shaders,
};

static void
panvk_internal_shader_destroy(struct vk_device *vk_dev,
                              struct vk_shader *vk_shader,
                              const VkAllocationCallbacks *pAllocator)
{
   struct panvk_device *dev = to_panvk_device(vk_dev);
   struct panvk_internal_shader *shader =
      container_of(vk_shader, struct panvk_internal_shader, vk);

   panvk_pool_free_mem(&shader->code_mem);

#if PAN_ARCH < 9
   panvk_pool_free_mem(&shader->rsd);
#else
   panvk_pool_free_mem(&shader->spd);
#endif

   vk_shader_free(&dev->vk, pAllocator, &shader->vk);
}

static const struct vk_shader_ops panvk_internal_shader_ops = {
   .destroy = panvk_internal_shader_destroy,
};

VkResult
panvk_per_arch(create_internal_shader)(
   struct panvk_device *dev, nir_shader *nir,
   struct pan_compile_inputs *compiler_inputs,
   struct panvk_internal_shader **shader_out)
{
   struct panvk_internal_shader *shader =
      vk_shader_zalloc(&dev->vk, &panvk_internal_shader_ops, nir->info.stage,
                       NULL, sizeof(*shader));
   if (shader == NULL)
      return panvk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result;
   struct util_dynarray binary;

   panvk_per_arch(compiler_lock)();

   pan_postprocess_nir(nir, compiler_inputs, &shader->info);

   util_dynarray_init(&binary, nir);
   pan_shader_compile(nir, compiler_inputs, &binary, &shader->info);

   panvk_per_arch(compiler_unlock)();

   unsigned bin_size = util_dynarray_num_elements(&binary, uint8_t);
   if (bin_size) {
      shader->code_mem = panvk_pool_upload_aligned(&dev->mempools.exec,
                                                   binary.data, bin_size, 128);
      if (!panvk_priv_mem_check_alloc(shader->code_mem)) {
         result = panvk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         goto err_free_shader;
      }
   }

   *shader_out = shader;
   return VK_SUCCESS;

err_free_shader:
   vk_shader_free(&dev->vk, NULL, &shader->vk);
   return result;
}

VkResult panvk_per_arch(create_shader)(
   struct panvk_device *dev, nir_shader *nir, struct panvk_shader **shader_out)
{
   const struct vk_pipeline_robustness_state rs = {
      .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT,
      .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .vertex_inputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
   };

   struct vk_shader_compile_info info = {
      .stage = nir->info.stage,
      .nir = nir,
      .robustness = &rs,
   };

   panvk_preprocess_nir(dev->vk.physical, nir, &rs);

   struct vk_shader *vk_shader;
   VkResult result = panvk_compile_shader(dev, &info, NULL, NULL, NULL, NULL,
                                          &vk_shader);
   if (result != VK_SUCCESS)
      return result;

   *shader_out = container_of(vk_shader, struct panvk_shader, vk);

   return VK_SUCCESS;
}
