/*
 * Copyright (C) 2020,2026 Collabora Ltd.
 * Copyright (C) 2022 Alyssa Rosenzweig
 * Copyright (C) 2025 Arm Ltd.
 * SPDX-License-Identifier: MIT
 */

#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "panfrost/compiler/pan_compiler.h"
#include "panfrost/compiler/pan_nir.h"
#include "util/perf/cpu_trace.h"
#include <sys/stat.h>

#include "panfrost/model/pan_model.h"
#include "valhall/valhall.h"
#include "bi_debug.h"
#include "bifrost_compile.h"
#include "bifrost_nir.h"
#include "compiler.h"
#include "../kraid/kraid.h"

static bool
bi_use_kraid(nir_shader *nir, unsigned arch)
{
   return pan_use_kraid(arch, nir->info.stage, nir->info.internal);
}

/*
 * Some operations are only available as 32-bit instructions. 64-bit floats are
 * unsupported and ints are lowered with nir_lower_int64.  Certain 8-bit and
 * 16-bit instructions, however, are lowered here.
 */
struct lower_bit_size_opts {
   bool use_kraid;
   unsigned arch;
};
static unsigned
bi_lower_bit_size(const nir_instr *instr, void *data)
{
   const struct lower_bit_size_opts *opts = data;
   switch (instr->type) {
   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      switch (alu->op) {
      case nir_op_fexp2:
      case nir_op_flog2:
      case nir_op_fpow:
         // Kraid can handle 16-bit fexp/flog/fpow on v12+
         if (opts->use_kraid && opts->arch >= 12)
            return 0;
         FALLTHROUGH;
      case nir_op_fsin:
      case nir_op_fcos:
      case nir_op_bit_count:
      case nir_op_bitfield_reverse:
         return (nir_src_bit_size(alu->src[0].src) == 32) ? 0 : 32;
      case nir_op_fround_even:
      case nir_op_fceil:
      case nir_op_ffloor:
      case nir_op_ffract:
      case nir_op_ftrunc:
      case nir_op_frexp_sig:
      case nir_op_frexp_exp:
         /* On v11+, FROUND.v2s16 is gone */
         if (opts->arch < 11)
            return 0;
         return (nir_src_bit_size(alu->src[0].src) == 32) ? 0 : 32;
      case nir_op_iadd:
      case nir_op_isub:
      case nir_op_iadd_sat:
      case nir_op_uadd_sat:
      case nir_op_isub_sat:
      case nir_op_usub_sat:
      case nir_op_ineg:
      case nir_op_iabs:
         /* On v11+, IABS.v4s8, IADD.v4s8 and ISUB.v4s8 are gone */
         if (opts->arch < 11)
            return 0;

         return (nir_src_bit_size(alu->src[0].src) == 8) ? 16 : 0;
      default:
         return 0;
      }
   }

   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);

      switch (intr->intrinsic) {
      case nir_intrinsic_ballot:
      case nir_intrinsic_ballot_relaxed:
         /* We only support ballot on 32-bit types. */
         return (nir_src_bit_size(intr->src[0]) == 32) ? 0 : 32;
      case nir_intrinsic_read_invocation:
         /* CLPER only supports 32-bit types. */
         return (intr->def.bit_size < 32) ? 32 : 0;
      default:
         return 0;
      }
   }

   default:
      return 0;
   }
}

/* Although Bifrost generally supports packed 16-bit vec2 and 8-bit vec4,
 * transcendentals are an exception. Also shifts because of lane size mismatch
 * (8-bit in Bifrost, 32-bit in NIR TODO - workaround!). Some conversions need
 * to be scalarized due to type size. */

static uint8_t
bi_vectorize_filter(const nir_instr *instr, const void *data)
{
   unsigned arch = *((unsigned *)data);

   if (instr->type == nir_instr_type_phi) {
      unsigned bit_size = nir_instr_as_phi(instr)->def.bit_size;
      if (bit_size == 8)
         return 4;
      if (bit_size == 16)
         return 2;
      return 1;
   }

   /* Do not vectorize all non-ALU instruction */
   if (instr->type != nir_instr_type_alu)
      return 0;

   const nir_alu_instr *alu = nir_instr_as_alu(instr);

   switch (alu->op) {
   case nir_op_ball_fequal2:
   case nir_op_ball_fequal3:
   case nir_op_ball_fequal4:
   case nir_op_ball_fequal5:
   case nir_op_ball_fequal8:
   case nir_op_ball_fequal16:
   case nir_op_bany_fnequal2:
   case nir_op_bany_fnequal3:
   case nir_op_bany_fnequal4:
   case nir_op_bany_fnequal5:
   case nir_op_bany_fnequal8:
   case nir_op_bany_fnequal16:
   case nir_op_ball_iequal2:
   case nir_op_ball_iequal3:
   case nir_op_ball_iequal4:
   case nir_op_ball_iequal5:
   case nir_op_ball_iequal8:
   case nir_op_ball_iequal16:
   case nir_op_bany_inequal2:
   case nir_op_bany_inequal3:
   case nir_op_bany_inequal4:
   case nir_op_bany_inequal5:
   case nir_op_bany_inequal8:
   case nir_op_bany_inequal16:
      return 1;
   case nir_op_fexp2:
   case nir_op_flog2:
   case nir_op_fpow:
   case nir_op_frcp:
   case nir_op_frsq:
   case nir_op_ishl:
   case nir_op_ishr:
   case nir_op_ushr:
   case nir_op_extract_u16:
   case nir_op_extract_i16:
   case nir_op_insert_u16:
      return 1;
   case nir_op_f2f16:
   case nir_op_f2f16_rtz:
   case nir_op_f2f16_rtne:
   case nir_op_u2f16:
   case nir_op_i2f16:
      /* On v10 and earlier we can take 2 32-bit floats as srcs, while on v11+
       * we lost all packed F16 conversions.
       */
      return (arch >= 11) ? 1 : 2;
   /* On v11+, we lost packed 16-bit frexp_*  */
   case nir_op_frexp_sig:
   case nir_op_frexp_exp:
      if (arch >= 11)
         return 1;

      break;
   default:
      break;
   }

   const uint8_t bit_size =
      MAX2(alu->def.bit_size, nir_src_bit_size(alu->src[0].src));

   if (bit_size == 1)
      return 0;
   else
      return MAX2(1, 32 / bit_size);
}

static bool
mem_vectorize_cb(unsigned align_mul, unsigned align_offset, unsigned bit_size,
                 unsigned num_components, int64_t hole_size,
                 nir_intrinsic_instr *low, nir_intrinsic_instr *high,
                 void *data)
{
   unsigned arch = *(unsigned *)data;

   if (hole_size > 0)
      return false;

   /* We have a hard limit of at most 4 components */
   if (num_components > 4)
      return false;

   const unsigned bytes = num_components * (bit_size / 8);
   const unsigned max_bytes = 128u / 8u; /* LOAD.i128 */

   if (bytes > max_bytes)
      return false;

   /* Valhall+ (v9+) supports unaligned load/store, so we don't need the
    * combined access to be naturally aligned.
    */
   if (arch >= 9)
      return true;

   const unsigned combined_align = nir_combined_align(align_mul, align_offset);
   return bytes <= combined_align;
}

static void
bi_optimize_loop(nir_shader *nir, unsigned arch, bool allow_copies)
{
   bool progress;

   do {
      progress = false;

      NIR_PASS(progress, nir, nir_split_array_vars, nir_var_function_temp);
      NIR_PASS(progress, nir, nir_shrink_vec_array_vars, nir_var_function_temp);
      NIR_PASS(progress, nir, nir_opt_deref);

      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_lower_wrmasks);

      if (allow_copies) {
         /* Only run this pass in the first call to bi_optimize_loop. Later
          * calls assume that we've lowered away any copy_deref instructions
          * and we don't want to introduce any more.
          */
         NIR_PASS(progress, nir, nir_opt_find_array_copies);
      }

      NIR_PASS(progress, nir, nir_opt_copy_prop_vars);
      NIR_PASS(progress, nir, nir_opt_dead_write_vars);
      NIR_PASS(progress, nir, nir_opt_combine_stores, nir_var_all);

      NIR_PASS(progress, nir, nir_lower_alu_width, bi_vectorize_filter, &arch);
      NIR_PASS(progress, nir, nir_opt_vectorize, bi_vectorize_filter, &arch);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_cse);

      nir_opt_peephole_select_options peephole_select_options = {
         .limit = 64,
         .expensive_alu_ok = true,
      };
      NIR_PASS(progress, nir, nir_opt_peephole_select,
               &peephole_select_options);
      NIR_PASS(progress, nir, nir_opt_idiv_const, 8);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_constant_folding);

      NIR_PASS(progress, nir, nir_opt_dead_cf);

      bool loop_progress = false;
      NIR_PASS(loop_progress, nir, nir_opt_loop);
      progress |= loop_progress;

      if (loop_progress) {
         /* If nir_opt_loop makes progress, then we need to clean things up
          * if we want any hope of nir_opt_if or nir_opt_loop_unroll to make
          * progress.
          */
         NIR_PASS(progress, nir, nir_opt_copy_prop);
         NIR_PASS(progress, nir, nir_opt_dce);
      }

      /* XXX: On Bifrost (G52), this cause a failure on
       * "dEQP-VK.graphicsfuzz.spv-composite-phi" and is related to an unknown
       * scheduling issue */
      if (arch >= 9)
         NIR_PASS(
            progress, nir, nir_opt_if,
            nir_opt_if_optimize_phi_true_false | nir_opt_if_avoid_64bit_phis);

      NIR_PASS(progress, nir, nir_opt_phi_to_bool);
      NIR_PASS(progress, nir, nir_opt_loop_unroll);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_undef);
   } while (progress);

   NIR_PASS(_, nir, nir_lower_undef_to_zero, NULL);

   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);
}

static void
bi_optimize_late(nir_shader *nir, unsigned arch,
                const struct pan_shader_info *info)
{
   bool use_kraid = bi_use_kraid(nir, arch);

   NIR_PASS(_, nir, nir_opt_shrink_stores, false /* shrink_image_store */);
   bi_optimize_loop(nir, arch, false /* allow_copies */);

   NIR_PASS(_, nir, nir_opt_shrink_vectors, false);

   NIR_PASS(_, nir, pan_nir_fuse_io_cvt, &info->varyings.formats);

   /* nir_lower_pack can generate split operations, execute algebraic again to
    * handle them */
   bool algebraic_progress = true;
   while (algebraic_progress) {
      algebraic_progress = false;
      NIR_PASS(algebraic_progress, nir, nir_opt_algebraic);
   }

   /* This is only needed because we support iadd64 but not isub64.
    * nir_opt_algebraic lowers isub64 into iadd64 + ineg64 and since ineg64 is
    * not supported either we lower that too.
    * TODO: wire up isub64 and ineg64, then remove this
    */
   NIR_PASS(_, nir, nir_lower_int64);

   /* Algebraic can materialize instructions with a bit_size that we need to lower */
   NIR_PASS(_, nir, nir_lower_bit_size, bi_lower_bit_size,
            &(struct lower_bit_size_opts) {
               .use_kraid = use_kraid,
               .arch = arch,
            });

   if (use_kraid) {
      NIR_PASS(_, nir, pan_nir_lower_trig);
      NIR_PASS(_, nir, pan_nir_lower_global_base);

      const nir_opt_offsets_options offset_options = {0};
      NIR_PASS(_, nir, nir_opt_offsets, &offset_options);
   }

   /* We need to cleanup after each iteration of late algebraic
    * optimizations, since otherwise NIR can produce weird edge cases
    * (like fneg of a constant) which we don't handle */
   bool late_algebraic = true;
   while (late_algebraic) {
      late_algebraic = false;
      NIR_PASS(late_algebraic, nir, nir_opt_algebraic_late);
      NIR_PASS(_, nir, nir_lower_alu_width, bi_vectorize_filter, &arch);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_opt_cse);
   }

   /* This opt currently helps on Bifrost but not Valhall */
   if (arch < 9)
      NIR_PASS(_, nir, bifrost_nir_opt_boolean_bitwise);

   /* Hoist loop-invariant code out of loops */
   NIR_PASS(_, nir, nir_opt_gcm, false /* value_number */);
   NIR_PASS(_, nir, nir_opt_dce);

   NIR_PASS(_, nir, pan_nir_lower_bool_to_bitsize);
   NIR_PASS(_, nir, nir_lower_alu_width, bi_vectorize_filter, &arch);
   NIR_PASS(_, nir, nir_opt_vectorize, bi_vectorize_filter, &arch);

   /* Prepass to simplify instruction selection */
   bool late_algebraic_progress = true;
   while (late_algebraic_progress) {
      late_algebraic_progress = false;
      NIR_PASS(late_algebraic_progress, nir, bifrost_nir_lower_algebraic_late,
               arch, use_kraid);
      late_algebraic |= late_algebraic_progress;
   }

   while (late_algebraic) {
      late_algebraic = false;
      NIR_PASS(late_algebraic, nir, nir_opt_algebraic_late);
      NIR_PASS(_, nir, nir_lower_alu_width, bi_vectorize_filter, &arch);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_dce);
      NIR_PASS(_, nir, nir_opt_cse);
   }

   /* Backend scheduler is purely local, so do some global optimizations
    * to reduce register pressure. */
   NIR_PASS(_, nir, nir_opt_sink, nir_move_all);
   NIR_PASS(_, nir, nir_opt_move, nir_move_all);
}

void
bifrost_preprocess_nir(nir_shader *nir, unsigned arch)
{
   MESA_TRACE_FUNC();

   /* The DISCARD instruction just flags the thread as discarded, but the
    * actual termination only happens when all threads in the quad are
    * discarded, or when an instruction with a .discard flow is
    * encountered (Valhall) or when a clause with a .terminate_discarded_thread
    * is reached (Bifrost).
    * We could do without nir_lower_terminate_to_demote(), but this allows
    * for extra dead-code elimination when code sections are detected as
    * being unused after a termination is crossed.
    */
   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, nir_lower_terminate_to_demote);
   } else if (nir->info.stage == MESA_SHADER_VERTEX) {
      if (arch <= 7)
         NIR_PASS(_, nir, pan_nir_lower_vertex_id);
   }

   /* Ensure that halt are translated to returns and get rid of them */
   NIR_PASS(_, nir, nir_lower_halt_to_return);
   NIR_PASS(_, nir, nir_lower_returns);

   /* Get rid of any global vars before we lower to scratch. */
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);

   bi_optimize_loop(nir, arch, true /* allow_copies */);

   NIR_PASS(_, nir, nir_lower_var_copies);
}

/* Workgroups may be merged if the structure of the workgroup is not software
 * visible. This is true if neither shared memory nor BARRIER instructions nor
 * subgroups are used. The hardware may be able to optimize compute shaders
 * that set this flag.
 *
 * From the vulkan spec version 1.4.317 section 9.25.8:
 *
 *    "For shaders that have defined workgroups, each invocation in a subgroup
 *     must be in the same local workgroup."
 */
bool
valhall_can_merge_workgroups(nir_shader *nir)
{
   if (nir->info.shared_size != 0)
      return false;

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            /* We only emit BARRIER instructions for workgroup execution
             * barriers. For subgroup execution barriers, the only consequence
             * of merging workgroups is that the scope may be larger, which is
             * allowed. */
            nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
            if (intrin->intrinsic == nir_intrinsic_barrier &&
                nir_intrinsic_execution_scope(intrin) == SCOPE_WORKGROUP)
               return false;

            /* This is in nir->info.uses_wide_subgroups, but we don't want to
             * force an extra nir_gather_shader_info call. */
            if (nir_intrinsic_has_semantic(intrin, NIR_INTRINSIC_SUBGROUP))
               return false;

            /* load_subgroup_invocation allows observing merged workgroups
             * because the first thread in the workgroup may have a nonzero
             * subgroup invocation and so on. We don't have to care about
             * load_subgroup_id, because we implement it by dividing the local
             * invocation id, so it doesn't care what the actual subgroup
             * layout is in hw.
             *
             * Note that these intrinsics do not have NIR_INTRINSIC_SUBGROUP
             * because they do not perform any communication with other
             * subgroup threads. */
            if (intrin->intrinsic == nir_intrinsic_load_subgroup_invocation)
               return false;
         }
      }
   }

   return true;
}

static bool
bi_lower_load_output(nir_builder *b, nir_intrinsic_instr *intr,
                     UNUSED void *data)
{
   if (intr->intrinsic != nir_intrinsic_load_output)
      return false;

   unsigned loc = nir_intrinsic_io_semantics(intr).location;
   assert(loc >= FRAG_RESULT_DATA0);
   unsigned rt = loc - FRAG_RESULT_DATA0;

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *conversion = nir_load_rt_conversion_pan(
      b, .base = rt, .src_type = nir_intrinsic_dest_type(intr));

   nir_def *lowered = nir_load_tile_pan(
      b, intr->def.num_components, intr->def.bit_size,
      pan_nir_tile_location_sample(b, loc, nir_imm_int(b, 0)),
      pan_nir_tile_default_coverage(b),
      conversion, .dest_type = nir_intrinsic_dest_type(intr),
      .io_semantics = nir_intrinsic_io_semantics(intr));

   nir_def_rewrite_uses(&intr->def, lowered);
   return true;
}

static bool
bifrost_nir_lower_load_output(nir_shader *nir)
{
   assert(nir->info.stage == MESA_SHADER_FRAGMENT);

   return nir_shader_intrinsics_pass(
      nir, bi_lower_load_output,
      nir_metadata_control_flow, NULL);
}

static bool
bytes_can_straddle_boundary(unsigned bytes, unsigned align_mul,
                            unsigned align_off, unsigned boundary)
{
   /* addr = k*align_mul + align_off */
   assert(IS_POT(align_mul));
   assert(align_off < align_mul);
   assert(IS_POT(boundary));

   if (align_mul >= boundary)
      return (align_off % boundary) + bytes > boundary;
   else
      return align_off + bytes > align_mul;
}

static nir_mem_access_size_align
size_align_for_bytes(uint8_t bytes, uint8_t bit_size,
                     uint32_t align_mul, uint32_t align_off)
{
   /* Grab the largest power of two which divides bytes */
   assert(bytes != 0);
   uint8_t bytes_max_bit_size = 8 << (ffs(bytes) - 1);

   /* Clamp the bit size if needed */
   bit_size = MIN3(bit_size, bytes_max_bit_size, 64);

   return (nir_mem_access_size_align) {
      .num_components = (bytes * 8) / bit_size,
      .bit_size = bit_size,
      .align = nir_combined_align(align_mul, align_off),
      .shift = nir_mem_access_shift_method_scalar,
   };
}

static nir_mem_access_size_align
scratch_access_size_align_v9(uint8_t bytes, uint8_t bit_size,
                             uint32_t align_mul, uint32_t align_off)
{
   /* On v9-v10, we must never straddle the 16-byte boundary. */
   while (bytes_can_straddle_boundary(bytes, align_mul, align_off, 16))
      bytes--;

   return size_align_for_bytes(bytes, bit_size, align_mul, align_off);
}

static nir_mem_access_size_align
scratch_access_size_align_v11(uint8_t bytes, uint8_t bit_size,
                              uint32_t align_mul, uint32_t align_off,
                              bool is_store)
{
   assert(align_off < align_mul);

   /* v11+ has complex rules based on how many bytes are accessed, check if the
    * access is legal, otherwise reduce the amount of bytes accessed.
    */
   for (; bytes > 1; bytes--) {
      switch (bytes) {
      case 2:
         /* Must not straddle 4 bytes boundaries */
         if (bytes_can_straddle_boundary(bytes, align_mul, align_off, 4))
            continue;

         return size_align_for_bytes(1, bit_size, align_mul, align_off);

      case 3:
         /* No restrictions for store */
         if (is_store)
            return size_align_for_bytes(3, 8, align_mul, align_off);

         /* We can do 3-byte loads as long as they're aligned to 4 bytes.
          * If align_off == 1, nir_lower_mem_access_bit_sizes() will upgrade
          * to an aligned 4-byte load and shift the result.
          */
         if (align_mul >= 4 && align_off <= 1)
            return size_align_for_bytes(3, 8, 4, 0);

         /* Otherwise, we have to split the load */
         continue;

      case 4:
      case 8:
      case 16:
         /* Must be 4-byte aligned */
         if (nir_combined_align(align_mul, align_off) < 4)
            continue;

         return size_align_for_bytes(bytes, bit_size, align_mul, align_off);

      case 6:
         if (is_store) {
            /* Stores must not straddle 4 bytes boundaries. */
            if (bytes_can_straddle_boundary(bytes, align_mul, align_off, 4))
               continue;

            return size_align_for_bytes(6, bit_size, align_mul, align_off);
         } else {
            /* Loads must be aligned to 4 bytes. */
            if (nir_combined_align(align_mul, align_off) < 4)
               continue;

            return size_align_for_bytes(6, bit_size, 4, 0);
         }

      default: /* 5, 7, 9-15 */
         /* All other sizes have to fall back to a smaller load */
         continue;
      }
   }

   /* 1-byte accesses are always unrestricted */
   assert(bytes == 1);
   return size_align_for_bytes(1, 8, align_mul, align_off);
}

static nir_mem_access_size_align
mem_access_size_align_cb(nir_intrinsic_op intrin, uint8_t bytes,
                         uint8_t bit_size, uint32_t align_mul,
                         uint32_t align_offset, bool offset_is_const,
                         enum gl_access_qualifier access, const void *cb_data)
{
   unsigned arch = *(unsigned *)cb_data;
   uint32_t align = nir_combined_align(align_mul, align_offset);
   assert(util_is_power_of_two_nonzero(align));

   bool is_scratch = intrin == nir_intrinsic_load_scratch ||
                     intrin == nir_intrinsic_store_scratch;

   /* No more than 16 bytes at a time. */
   bytes = MIN2(bytes, 16);

   /* TLS memory requires special alignment, handle it separately */
   if (arch >= 9 && is_scratch) {
      bool is_store = intrin == nir_intrinsic_store_scratch;

      if (arch >= 11)
         return scratch_access_size_align_v11(bytes, bit_size, align_mul,
                                                align_offset, is_store);
      else
         return scratch_access_size_align_v9(bytes, bit_size, align_mul,
                                             align_offset);
   }

   /* All loads must be aligned up to the next power of two of their byte
    * size. If we have insufficient alignment, split into smaller loads.
    *
    * Valhall+ (v9+) supports unaligned global/shared accesses, so we don't
    * split them for alignment there.
    */
   unsigned required_align = util_next_power_of_two(bytes);
   if (arch >= 9) {
      required_align = MIN2(align, required_align);
   } else if (align < required_align) {
      bytes = align;
      required_align = bytes;
   }

   /* If the number of bytes is a multiple of 4, use 32-bit loads. Else if it's
    * a multiple of 2, use 16-bit loads. Else use 8-bit loads.
    *
    * But if we're only aligned to 1 byte, use 8-bit loads. If we're only
    * aligned to 2 bytes, use 16-bit loads, unless we needed 8-bit loads due to
    * the size.
    */
   if ((bytes & 1) || (align == 1))
      bit_size = 8;
   else if ((bytes & 2) || (align == 2))
      bit_size = 16;
   else if (bit_size >= 32)
      bit_size = 32;

   unsigned num_comps = MIN2(bytes / (bit_size / 8), 4);

   /* Push constants require 32-bit loads. */
   if (intrin == nir_intrinsic_load_push_constant) {
      /* We need to read also the "padding" sitting between the 4-byte boundary
       * and the data we require, for align_mul >= 4 that is align_offset
       * directly, otherwise we need to find the worst possible aligned address
       */
      unsigned pad = align_mul >= 4 ? (align_offset % 4) :
                                      (align_offset + 4 - align_mul);
      num_comps = DIV_ROUND_UP(pad + bytes, 4);
      bit_size = MAX2(bit_size, 32);
      required_align = 4;
   }

   return (nir_mem_access_size_align){
      .num_components = num_comps,
      .bit_size = bit_size,
      .align = required_align,
      .shift = nir_mem_access_shift_method_scalar,
   };
}

static bool
nir_shader_has_local_variables(const nir_shader *nir)
{
   nir_foreach_function(func, nir) {
      if (func->impl && !exec_list_is_empty(&func->impl->locals))
         return true;
   }

   return false;
}

static bool pan_nir_lower_buf_image_access(nir_shader *nir, unsigned arch);

/* LOCAL (Valkyrie, RP4-93): nir_lower_scratch_to_var() backs all of scratch
 * with one array, so a single dynamically indexed access (the tessellator's
 * per-edge state, indexed by the edge loop counter) keeps every word of it in
 * scratch, constant-offset ones included: 1.8 KiB of TLS per thread for the
 * libpan tessellator, whose scratch traffic made it ~20x slower than its
 * counting pass. Split it instead: the words only accessed at constant
 * offsets go to an array with only direct access (promoted to SSA), and each
 * range the dynamic accesses can reach gets its own array (small ones become
 * if/else trees). The ranges come from a bounds walk of the offset, with loop
 * induction variables bounded by the loop's trip count. */
#define BI_SCRATCH_UNB UINT64_MAX

/* Constant-offset scratch stores, for the bounds of a value loaded back
 * (an index kept in scratch). NULL stores = some store has a dynamic offset,
 * so a loaded value is unbounded. */
struct bi_scratch_stores {
   nir_intrinsic_instr **stores;
   unsigned count;
};

static void bi_scratch_bounds_(const struct bi_scratch_stores *st, nir_scalar s,
                               uint64_t *lo, uint64_t *hi, unsigned depth);

#define bi_scratch_bounds(s, lo, hi, depth)                                    \
   bi_scratch_bounds_(st, s, lo, hi, depth)

static void
bi_scratch_bounds_(const struct bi_scratch_stores *st, nir_scalar s,
                   uint64_t *lo, uint64_t *hi, unsigned depth)
{
   *lo = 0;
   *hi = BI_SCRATCH_UNB;
   if (depth > 24)
      return;

   if (nir_scalar_is_const(s)) {
      /* The low word: a 62-bit generic address has its tag in the high one
       * (the high word of a 62-bit generic scratch address is a tag). */
      *lo = *hi = (uint32_t)nir_scalar_as_uint(s);
      return;
   }

   nir_instr *instr = nir_def_instr(s.def);
   if (instr->type == nir_instr_type_phi) {
      nir_block *block = instr->block;
      nir_cf_node *parent = block->cf_node.parent;
      if (parent && parent->type == nir_cf_node_loop &&
          nir_loop_first_block(nir_cf_node_as_loop(parent)) == block) {
         nir_loop *loop = nir_cf_node_as_loop(parent);
         if (!loop->info || loop->info->complex_loop ||
             !loop->info->max_trip_count || !loop->info->induction_vars)
            return;
         struct hash_entry *e =
            _mesa_hash_table_search(loop->info->induction_vars, s.def);
         if (!e)
            return;
         nir_loop_induction_variable *iv = e->data;
         if (iv->basis != s.def || !iv->init_src || !iv->update_src ||
             !nir_src_is_const(*iv->init_src) ||
             !nir_src_is_const(iv->update_src->src))
            return;
         nir_alu_instr *upd = nir_def_as_alu(iv->def);
         if (upd->op != nir_op_iadd)
            return;
         int64_t init = nir_src_as_int(*iv->init_src);
         int64_t step = nir_src_as_int(iv->update_src->src);
         if (init < 0 || step <= 0 || step > (1 << 16))
            return;
         *lo = init;
         *hi = init + (uint64_t)step * loop->info->max_trip_count;
         return;
      }

      /* An if/else merge: the union of its sources. */
      uint64_t l = BI_SCRATCH_UNB, h = 0;
      nir_foreach_phi_src(src, nir_def_as_phi(s.def)) {
         uint64_t sl, sh;
         bi_scratch_bounds(nir_get_scalar(src->src.ssa, s.comp), &sl, &sh,
                           depth + 1);
         l = MIN2(l, sl);
         h = MAX2(h, sh);
      }
      *lo = l;
      *hi = h;
      return;
   }

   if (instr->type == nir_instr_type_intrinsic &&
       nir_instr_as_intrinsic(instr)->intrinsic ==
          nir_intrinsic_load_scratch) {
      nir_intrinsic_instr *ld = nir_instr_as_intrinsic(instr);
      if (!st || !st->stores || !nir_src_is_const(ld->src[0]) ||
          ld->def.bit_size != 32)
         return;
      const uint64_t w = nir_src_as_uint(ld->src[0]);
      uint64_t l = BI_SCRATCH_UNB, h = 0;
      bool any = false;
      for (unsigned i = 0; i < st->count; i++) {
         nir_intrinsic_instr *sti = st->stores[i];
         if (nir_src_as_uint(sti->src[1]) != w)
            continue;
         uint64_t sl, sh;
         bi_scratch_bounds(nir_get_scalar(sti->src[0].ssa, 0), &sl, &sh,
                           depth + 4);
         l = MIN2(l, sl);
         h = MAX2(h, sh);
         any = true;
      }
      if (!any)
         return;
      *lo = l;
      *hi = h;
      return;
   }

   if (instr->type != nir_instr_type_alu)
      return;

   nir_alu_instr *alu = nir_def_as_alu(s.def);
   uint64_t l0, h0, l1 = 0, h1 = 0;
   const unsigned n = nir_op_infos[alu->op].num_inputs;
   if (alu->op == nir_op_bcsel) {
      uint64_t l2, h2;
      bi_scratch_bounds(nir_scalar_chase_alu_src(s, 1), &l1, &h1, depth + 1);
      bi_scratch_bounds(nir_scalar_chase_alu_src(s, 2), &l2, &h2, depth + 1);
      *lo = MIN2(l1, l2);
      *hi = MAX2(h1, h2);
      return;
   }
   bi_scratch_bounds(nir_scalar_chase_alu_src(s, 0), &l0, &h0, depth + 1);
   if (n > 1)
      bi_scratch_bounds(nir_scalar_chase_alu_src(s, 1), &l1, &h1, depth + 1);
   const bool c1 = n > 1 && l1 == h1;

   switch (alu->op) {
   case nir_op_mov:
   case nir_op_u2u64:
   case nir_op_u2u32:
      if (alu->op == nir_op_u2u32 && h0 > UINT32_MAX)
         return;
      *lo = l0;
      *hi = h0;
      return;
   case nir_op_i2i64:
      if (h0 > INT32_MAX)
         return;
      *lo = l0;
      *hi = h0;
      return;
   case nir_op_pack_64_2x32_split:
      /* The high word of a 62-bit generic scratch address is its tag:
       * the accesses only use the low word (the high word of a 62-bit generic scratch address is a tag). */
      if (l1 != h1)
         return;
      *lo = l0;
      *hi = h0;
      return;
   case nir_op_iadd:
      if (h0 == BI_SCRATCH_UNB || h1 == BI_SCRATCH_UNB ||
          h0 + h1 < h0 || h0 + h1 > UINT32_MAX)
         return;
      *lo = l0 + l1;
      *hi = h0 + h1;
      return;
   case nir_op_ishl:
      if (!c1 || l1 > 16 || h0 > (UINT32_MAX >> l1))
         return;
      *lo = l0 << l1;
      *hi = h0 << l1;
      return;
   case nir_op_imul:
      if (!c1 || l1 > (1 << 16) || (l1 && h0 > UINT32_MAX / l1))
         return;
      *lo = l0 * l1;
      *hi = h0 * l1;
      return;
   case nir_op_ushr:
      if (!c1 || l1 > 31)
         return;
      *lo = l0 >> l1;
      *hi = h0 == BI_SCRATCH_UNB ? (UINT32_MAX >> l1) : (h0 >> l1);
      return;
   case nir_op_iand:
      if (l0 == h0 && c1) {
         *lo = *hi = l0 & l1;
         return;
      }
      /* An alignment mask, ~(2^k - 1): monotonic. */
      if (c1 && h0 != BI_SCRATCH_UNB && l1 <= UINT32_MAX &&
          util_is_power_of_two_nonzero64((~l1 & UINT32_MAX) + 1)) {
         *lo = l0 & l1;
         *hi = h0 & l1;
         return;
      }
      *lo = 0;
      *hi = MIN2(h0, h1);
      return;
   case nir_op_umin:
      *lo = MIN2(l0, l1);
      *hi = MIN2(h0, h1);
      return;
   default:
      return;
   }
}

static nir_mem_access_size_align
bi_scratch_scalar_cb(nir_intrinsic_op intrin, uint8_t bytes, uint8_t bit_size,
                     uint32_t align, uint32_t align_offset,
                     bool offset_is_const, enum gl_access_qualifier access,
                     const void *cb_data)
{
   return (nir_mem_access_size_align){
      .num_components = 1,
      .bit_size = 32,
      .align = 4,
      .shift = nir_mem_access_shift_method_scalar,
   };
}

static nir_def *
bi_scratch_offset(nir_intrinsic_instr *intr)
{
   return intr->intrinsic == nir_intrinsic_store_scratch ? intr->src[1].ssa
                                                         : intr->src[0].ssa;
}

static bool
bi_lower_scratch_to_split_vars(nir_shader *nir)
{
   const unsigned words = DIV_ROUND_UP(nir->scratch_size, 4);
   if (!words)
      return false;

   nir_lower_mem_access_bit_sizes_options opts = {
      .modes = nir_var_shader_temp | nir_var_function_temp,
      .callback = bi_scratch_scalar_cb,
   };
   NIR_PASS(_, nir, nir_lower_mem_access_bit_sizes, &opts);
   /* The byte accesses it split leave iand(const, ~3) offsets. */
   NIR_PASS(_, nir, nir_opt_constant_folding);

   nir_foreach_function_impl(impl, nir) {
      nir_metadata_require(impl, nir_metadata_loop_analysis, nir_var_all,
                           false);

      struct util_dynarray stl = UTIL_DYNARRAY_INIT;
      bool dyn_store = false;
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic ||
                nir_instr_as_intrinsic(instr)->intrinsic !=
                   nir_intrinsic_store_scratch)
               continue;
            nir_intrinsic_instr *sti = nir_instr_as_intrinsic(instr);
            if (nir_src_is_const(sti->src[1]))
               util_dynarray_append(&stl, sti);
            else
               dyn_store = true;
         }
      }
      struct bi_scratch_stores stores = {
         .stores = dyn_store ? NULL : stl.data,
         .count = util_dynarray_num_elements(&stl, nir_intrinsic_instr *),
      };
      const struct bi_scratch_stores *st = &stores;
      struct hash_table *lw_ht = _mesa_pointer_hash_table_create(NULL);

      /* Word ranges of the dynamic accesses, merged into regions. */
      unsigned *rstart = calloc(words + 1, sizeof(unsigned));
      int *region = malloc(words * sizeof(int));
      bool *dyn = calloc(words, sizeof(bool));
      for (unsigned w = 0; w < words; w++)
         region[w] = -1;

      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_scratch &&
                intr->intrinsic != nir_intrinsic_store_scratch)
               continue;
            nir_def *off = bi_scratch_offset(intr);
            if (nir_src_is_const(nir_src_for_ssa(off)))
               continue;
            uint64_t lo, hi;
            bi_scratch_bounds(nir_get_scalar(off, 0), &lo, &hi, 0);
            if (hi == BI_SCRATCH_UNB || lo > hi) {
               lo = 0;
               hi = words * 4 - 1;
            }
            unsigned lw = MIN2(lo / 4, words - 1);
            unsigned hw = MIN2(hi / 4, words - 1);
            _mesa_hash_table_insert(lw_ht, intr, (void *)(uintptr_t)(lw + 1));
            /* Mark [lw, hw] and link it as one range: dyn[w] for w > lw
             * means "joined to the previous word". */
            for (unsigned w = lw; w <= hw; w++) {
               if (w > lw)
                  dyn[w] = true;
               if (region[w] < 0)
                  region[w] = 0;
            }
         }
      }

      /* Regions: maximal runs of covered words joined by dyn[]. */
      unsigned nr = 0;
      for (unsigned w = 0; w < words; w++) {
         if (region[w] < 0)
            continue;
         if (w == 0 || region[w - 1] < 0 || !dyn[w]) {
            rstart[nr] = w;
            nr++;
         }
         region[w] = nr - 1;
      }

      const glsl_type *stype = glsl_array_type(glsl_uint_type(), words, 1);
      nir_variable *svar = nir_local_variable_create(impl, stype, "scratch");
      nir_variable **rvar = calloc(MAX2(nr, 1), sizeof(nir_variable *));
      for (unsigned r = 0; r < nr; r++) {
         unsigned end = r + 1 < nr ? rstart[r + 1] : words;
         unsigned len = 0;
         for (unsigned w = rstart[r]; w < end && region[w] == (int)r; w++)
            len++;
         rvar[r] = nir_local_variable_create(
            impl, glsl_array_type(glsl_uint_type(), len, 1), "scratch_dyn");
      }

      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_scratch &&
                intr->intrinsic != nir_intrinsic_store_scratch)
               continue;

            b.cursor = nir_before_instr(instr);
            nir_def *off = bi_scratch_offset(intr);
            nir_variable *var;
            nir_def *index;
            if (nir_src_is_const(nir_src_for_ssa(off))) {
               /* The low word, as above. */
               unsigned w =
                  MIN2((uint32_t)nir_src_as_uint(nir_src_for_ssa(off)) / 4,
                       words - 1);
               if (region[w] >= 0) {
                  var = rvar[region[w]];
                  index = nir_imm_intN_t(&b, w - rstart[region[w]],
                                         nir_get_ptr_bitsize(nir));
               } else {
                  var = svar;
                  index = nir_imm_intN_t(&b, w, nir_get_ptr_bitsize(nir));
               }
            } else {
               struct hash_entry *he = _mesa_hash_table_search(lw_ht, intr);
               assert(he);
               const unsigned lw = (uintptr_t)he->data - 1;
               const unsigned r = region[lw];
               assert(region[lw] >= 0);
               var = rvar[r];
               /* The low word only: a 62-bit generic address keeps its
                * tag in the high word, which would break the if/else
                * trees' compares. */
               index = nir_u2u32(&b, nir_udiv_aligned_4(&b, off));
               if (rstart[r])
                  index = nir_iadd_imm(&b, index, -(int64_t)rstart[r]);
               index = nir_u2uN(&b, index, nir_get_ptr_bitsize(nir));
            }

            if (intr->intrinsic == nir_intrinsic_store_scratch) {
               nir_store_array_var(&b, var, index, intr->src[0].ssa,
                                   nir_component_mask(1));
            } else {
               nir_def_rewrite_uses(&intr->def,
                                    nir_load_array_var(&b, var, index));
            }
            nir_instr_remove(instr);
         }
      }

      util_dynarray_fini(&stl);
      _mesa_hash_table_destroy(lw_ht, NULL);
      free(rvar);
      free(dyn);
      free(region);
      free(rstart);
      nir_progress(true, impl, nir_metadata_control_flow);
   }

   nir->scratch_size = 0;

   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_dce);
   } while (progress);

   return true;
}

/* LOCAL (Valkyrie, RP4-93): nir_lower_scratch_to_var() indexes the variable
 * with udiv_aligned_4(offset), and the scratch offsets of the OpenCL kernels
 * (libpan, 62-bit generic pointers) are 64-bit. nir_opt_algebraic_late()
 * turns that into a 64-bit ushr after int64 lowering has run, and the backend
 * has no 64-bit shift (it emitted a v4i8 shift of the low word: dynamically
 * indexed private arrays read the wrong slot, e.g. the tessellator's
 * per-edge state). Split the 64-bit ones into 32-bit shifts here. */
static bool
bi_lower_udiv_aligned_4_64(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->op != nir_op_udiv_aligned_4 || alu->def.bit_size != 64)
      return false;

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *lo = nir_unpack_64_2x32_split_x(b, src);
   nir_def *hi = nir_unpack_64_2x32_split_y(b, src);
   nir_def *res = nir_pack_64_2x32_split(
      b, nir_ior(b, nir_ushr_imm(b, lo, 2), nir_ishl_imm(b, hi, 30)),
      nir_ushr_imm(b, hi, 2));
   nir_def_replace(&alu->def, res);
   return true;
}
static bool bi_should_idvs(nir_shader *nir, const struct pan_compile_inputs *inputs);
static bool bifrost_nir_lower_vs_atomics(nir_shader *nir);

void
bifrost_postprocess_nir(nir_shader *nir,
                        const struct pan_compile_inputs *inputs,
                        struct pan_shader_info *info)
{
   MESA_TRACE_FUNC();

   const unsigned gpu_arch = inputs->arch;

   if (gpu_arch >= 9)
      NIR_PASS(_, nir, pan_nir_lower_image_64bit);

   NIR_PASS(_, nir, nir_lower_image_atomics_to_global, NULL, NULL);

   /* on Bifrost, lower MSAA load/stores to 3D load/stores */
   if (gpu_arch < 9)
      NIR_PASS(_, nir, pan_nir_lower_image_ms);

   NIR_PASS(_, nir, pan_nir_lower_buf_image_access, gpu_arch);

   /* We assume that UBO and SSBO were lowered, let's move things around. */
   NIR_PASS(_, nir, nir_opt_sink, nir_move_all);
   NIR_PASS(_, nir, nir_opt_move, nir_move_all);

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, nir_lower_is_helper_invocation);
      NIR_PASS(_, nir, pan_nir_lower_helper_invocation);
      NIR_PASS(_, nir, pan_nir_lower_sample_pos);
      NIR_PASS(_, nir, nir_lower_frag_coord_to_pixel_coord);
      NIR_PASS(_, nir, pan_nir_lower_var_special_pan);

      NIR_PASS(_, nir, nir_lower_mediump_io, nir_var_shader_out, 0, false);

      NIR_PASS(_, nir, bifrost_nir_lower_load_output);

      /* Collect format varyings */
      pan_varying_collect_formats(&info->varyings.formats, nir, gpu_arch,
                                  false);

      NIR_PASS(_, nir, pan_nir_resize_varying_io, &info->varyings.formats,
               inputs->varying_layout ?: &info->varyings.formats);
      NIR_PASS(_, nir, nir_lower_io_to_scalar, nir_var_shader_in, NULL, NULL);
      NIR_PASS(_, nir, nir_opt_vectorize_io, nir_var_shader_in, false);

      if (!inputs->is_blend)
         NIR_PASS(_, nir, pan_nir_lower_fs_inputs, gpu_arch,
                  inputs->varying_layout, info);

      /* Blit shaders may not need to run ATEST, since ATEST is not needed if
       * early-z is forced, alpha-to-coverage is disabled, and there are no
       * writes to the coverage mask. The latter two are satisfied for all
       * blit shaders, so we just care about early-z, which blit shaders force
       * iff they do not write depth or stencil
       */
      const bool emit_zs =
         nir->info.outputs_written & (BITFIELD_BIT(FRAG_RESULT_DEPTH) |
                                      BITFIELD_BIT(FRAG_RESULT_STENCIL));
      const bool skip_atest = inputs->is_blit && !emit_zs;
      NIR_PASS(_, nir, pan_nir_lower_fs_outputs, skip_atest, gpu_arch,
               inputs->model, inputs->fragcolor_nr_cbufs);
   } else if (nir->info.stage == MESA_SHADER_VERTEX) {
      NIR_PASS(_, nir, nir_lower_viewport_transform);
      NIR_PASS(_, nir, nir_lower_point_size, 1.0, 0.0);

      /* Copy varying format & Layout */
      assert(inputs->varying_layout);
      memcpy(&info->varyings.formats, inputs->varying_layout,
             sizeof(*inputs->varying_layout));

      NIR_PASS(_, nir, pan_nir_resize_varying_io, &info->varyings.formats,
               &info->varyings.formats);

      info->vs.idvs = bi_should_idvs(nir, inputs);

      if (info->vs.idvs && nir->info.writes_memory)
         NIR_PASS(_, nir, bifrost_nir_lower_vs_atomics);

      /* Needs to run after lower_vs_atomics as it inserts operations between
       * ssbo_atomic and store_output */
      NIR_PASS(_, nir, pan_nir_lower_noperspective_vs);
      NIR_PASS(_, nir, pan_nir_lower_vs_inputs);
      NIR_PASS(_, nir, pan_nir_lower_vs_outputs, gpu_arch,
               inputs->varying_layout, info->vs.idvs,
               &info->vs.needs_extended_fifo);
   } else if (nir->info.stage == MESA_SHADER_COMPUTE) {
      /* This may be a SW VS, which still has a varying layout */
      if (inputs->varying_layout)
         memcpy(&info->varyings.formats, inputs->varying_layout,
                sizeof(*inputs->varying_layout));
   }

   NIR_PASS(_, nir, pan_nir_lower_tex, gpu_arch);
   NIR_PASS(_, nir, pan_nir_lower_image, gpu_arch);

   /* Remove useless movs left behind from lower_io_to_scalar/vectorize_io */
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);

   if (bi_use_kraid(nir, gpu_arch) && nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, pan_nir_opt_var_tex, gpu_arch);

   /* CSE helps expose loads from the same resource. load_store_vectorize
    * does not vectorize loads if they are not from the same resource
    * (determined by the SSA value of the source).
    */
   NIR_PASS(_, nir, nir_opt_cse);

   /* Why aren't we vectorizing nir_var_shader_temp?
    * Basically, the current RA doesn't know rematerialization and is still
    * learning spills, if we vectorize temp stores it might create long-lived
    * COLLECTs that make the RA fall off the bicycle and create very scary spills.
    * (spills that are just other temp STORE/LOADs).
    *
    * Really hope that a Metroid boss hears my prayer and saves the day soon!
    * test case: dEQP-VK.subgroups.ballot_broadcast.compute.subgroupbroadcast_u8vec3
    * TODO: Fix RA and re-enable temp vectorization.
    */
   nir_load_store_vectorize_options vectorize_opts = {
      .modes = nir_var_mem_global |
               nir_var_mem_shared |
               nir_var_mem_ubo /* | nir_var_mem_temp */,
      .callback = mem_vectorize_cb,
      .cb_data = (void *)&gpu_arch,
      .robust_modes = inputs->robust_modes,
   };

   /* Only allow vectorization of SSBOs when no robustness2 is configured */
   if (!(inputs->robust_modes & nir_var_mem_ssbo))
      vectorize_opts.modes |= nir_var_mem_ssbo;

   NIR_PASS(_, nir, nir_opt_load_store_vectorize, &vectorize_opts);

   /* Our OpenCL compiler (src/panfrost/clc/pan_compile.c) has a very weird and
    * suboptimal optimization pipeline that results in a lot of unoptimized
    * memcpys and sparse scratch space.  That code is still being used for
    * panlib, so we try to re-optimize it here.
    * TODO: If you want to remove this pass, first optimize clc libpan on v9
    *       until it doesn't emit kilobytes of scratch access.
    */
   /* LOCAL (Valkyrie, RP4-93): the split version for internal (libpan)
    * shaders, see bi_lower_scratch_to_split_vars(). */
   const bool split_scratch =
      nir->info.internal && !getenv("VALK_NO_SCRATCH_SPLIT");
   if (split_scratch)
      NIR_PASS(_, nir, bi_lower_scratch_to_split_vars);
   else
      NIR_PASS(_, nir, nir_lower_scratch_to_var);
   NIR_PASS(_, nir, nir_shader_alu_pass, bi_lower_udiv_aligned_4_64,
            nir_metadata_control_flow, NULL);

   if (nir_shader_has_local_variables(nir)) {
      /* Lower indirect access on small arrays to if/else trees.  After
       * vars_to_ssa and copy propagation, these will often end up as just a
       * handful of MUX instructions instead of memory access.  The threshold
       * of 8 array elements is chosen fairly arbitrarily.
       */
      NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
               nir_var_function_temp, split_scratch ? 32 : 8);

      /* Turn the deref loads/stores we just made direct into SSA values */
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_opt_dce);

      /* Get rid of any dead function_temp variables so they don't get
       * assigned scratch space by vars_to_explicit_types().
       */
      NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);

      /* This can create illegal memory accesses for TLS (Ex: struct with
       * four uint32_t + memcpy).  Let nir_lower_mem_access_bit_sizes split it.
       * bandwith is more important than instruction count.
       */
      NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_function_temp,
               glsl_get_natural_size_align_bytes);

      nir_address_format scratch_addr_format =
         nir_get_ptr_bitsize(nir) == 64 ? nir_address_format_32bit_offset_as_64bit
                                        : nir_address_format_32bit_offset;

      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_function_temp,
               scratch_addr_format);
   }

   nir_lower_mem_access_bit_sizes_options mem_size_options = {
      .modes = nir_var_mem_ubo | nir_var_mem_push_const | nir_var_mem_ssbo |
               nir_var_mem_constant | nir_var_mem_task_payload |
               nir_var_shader_temp | nir_var_function_temp |
               nir_var_mem_global | nir_var_mem_shared,
      .callback = mem_access_size_align_cb,
      .cb_data = (void *) &gpu_arch,
   };
   NIR_PASS(_, nir, nir_lower_mem_access_bit_sizes, &mem_size_options);

   nir_divergence_analysis(nir);

   /* Write the .skip_helpers modifier when possible */
   if (bi_use_kraid(nir, gpu_arch) && nir->info.stage == MESA_SHADER_FRAGMENT) {
      nir_opt_load_skip_helpers_options skip_helper_opts = {
         .no_add_divergence = true,
         .intrinsic_cb = NULL, /* Only tex instrs need .skip (TODO: bifrost) */
         .intrinsic_cb_data = NULL,
      };
      NIR_PASS(_, nir, nir_opt_load_skip_helpers, &skip_helper_opts);
   }

   /* The divergent scratch lowering must come after mem access bit lowering */
   NIR_PASS(_, nir, pan_nir_lower_divergent_scratch, gpu_arch);
   if (bi_use_kraid(nir, gpu_arch))
      NIR_PASS(_, nir, pan_nir_lower_mem_to_global);

   nir_lower_ssbo_options ssbo_opts = {
      .native_loads = gpu_arch >= 9,
      .native_offset = gpu_arch >= 9,
   };
   NIR_PASS(_, nir, nir_lower_ssbo, &ssbo_opts);

   /* pan_compile leaves the model to NULL, so use a fake one in that case. */
   unsigned gpu_prod_id = inputs->model ? inputs->model->gpu_prod_id
                                        : PAN_PROD_ID(inputs->arch, 0, 0);

   /*
    * Lower subgroups ops before lowering int64: nir_lower_int64 doesn't know
    * how to lower imul reductions and scans.
    */
   bool lower_subgroups_progress = false;
   NIR_PASS(lower_subgroups_progress, nir, pan_nir_lower_subgroups,
            gpu_prod_id);

   /* lower_subgroups creates vars, clean them up before lower_64bit_phis */
   if (lower_subgroups_progress)
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);

   /* Lower constant idiv before we lower 64-bit integers */
   NIR_PASS(_, nir, nir_opt_idiv_const, 8);

   /* Lower 64-bit integers */
   NIR_PASS(_, nir, nir_lower_64bit_phis);
   NIR_PASS(_, nir, nir_lower_int64);

   const nir_lower_idiv_options lower_idiv_opts = {
      .allow_fp16 = true,
   };
   NIR_PASS(_, nir, nir_lower_idiv, &lower_idiv_opts);

   NIR_PASS(_, nir, nir_lower_flrp, 16 | 32 | 64, false /* always_precise */);
   NIR_PASS(_, nir, nir_lower_alu); /* Lower [iu]mul_high */

   /* Lower bit sizes and vector widths */
   NIR_PASS(_, nir, nir_lower_bit_size, bi_lower_bit_size,
            &(struct lower_bit_size_opts) {
               .use_kraid = bi_use_kraid(nir, gpu_arch),
               .arch = gpu_arch,
            });
   NIR_PASS(_, nir, nir_lower_alu_width, bi_vectorize_filter, &gpu_arch);
   NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
   NIR_PASS(_, nir, nir_lower_phis_to_scalar, bi_vectorize_filter, &gpu_arch);

   bi_optimize_loop(nir, gpu_arch, false /* allow_copies */);
}

static bool
lower_buf_image_access(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_image_texel_address:
   case nir_intrinsic_image_load:
   case nir_intrinsic_image_store:
      break;
   default:
      return false;
   }
   enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
   if (dim != GLSL_SAMPLER_DIM_BUF)
      return false;

   unsigned *arch = data;
   b->cursor = nir_before_instr(&intr->instr);

   nir_def *res_handle = intr->src[0].ssa;
   nir_def *buf_index = nir_channel(b, intr->src[1].ssa, 0);

   /* On pre-Valhall, LEA_ATTR encodes the register format in the conversion
    * descriptor; the LOAD_CVT and ST_CVT format fields are not encoded.
    *
    * Use F16 for 16-bit float operations, while 32-bit operations use
    * auto32 to avoid clamping.  Due to SPIR-V limitations, the source type
    * is not fully reliable: it reports uint32 even for write_imagei,
    * causing a u32 -> s32 -> u32 roundtrip.
    */
   nir_alu_type cvt_type = 32; /* auto32 */
   if (intr->intrinsic == nir_intrinsic_image_store &&
       intr->src[3].ssa->bit_size == 16) {
      ASSERTED nir_alu_type T = nir_intrinsic_src_type(intr);

      assert(nir_alu_type_get_base_type(T) == nir_type_float);
      cvt_type = nir_type_float16;
   } else if (intr->intrinsic == nir_intrinsic_image_load &&
              intr->def.bit_size == 16) {
      ASSERTED nir_alu_type T = nir_intrinsic_dest_type(intr);

      assert(nir_alu_type_get_base_type(T) == nir_type_float);
      cvt_type = nir_type_float16;
   }

   nir_def *texel_addr, *icd;
   if (*arch >= 9) {
      texel_addr = nir_lea_buf_pan(b, res_handle, buf_index);
      icd = pan_nir_load_va_buf_cvt(b, res_handle);
   } else {
      nir_def *attr = nir_lea_attr_pan(b, res_handle, buf_index,
                                       nir_imm_int(b, 0),
                                       .src_type = cvt_type,
                                       .desc_set = BI_TABLE_ATTRIBUTE_1);
      texel_addr = nir_channels(b, attr, BITFIELD_MASK(2));
      icd = nir_channel(b, attr, 2);
   }
   texel_addr = nir_pack_64_2x32(b, texel_addr);

   switch (intr->intrinsic) {
   case nir_intrinsic_image_texel_address:
      nir_def_replace(&intr->def, texel_addr);
      break;
   case nir_intrinsic_image_load: {
      nir_def *loaded_mem = nir_load_global_cvt_pan(
         b, intr->def.num_components, intr->def.bit_size, texel_addr, icd,
         .dest_type = nir_intrinsic_dest_type(intr));
      nir_def_replace(&intr->def, loaded_mem);
      break;
   }
   case nir_intrinsic_image_store: {
      nir_def *value = intr->src[3].ssa;
      nir_store_global_cvt_pan(b, value, texel_addr, icd,
                               .src_type = cvt_type);
      nir_instr_remove(&intr->instr);
      break;
   }
   default:
      UNREACHABLE("Unexpected intrinsic");
   }

   return true;
}

static bool
pan_nir_lower_buf_image_access(nir_shader *shader, unsigned arch)
{
   return nir_shader_intrinsics_pass(shader, lower_buf_image_access,
                                     nir_metadata_control_flow, &arch);
}

/* Decide if Index-Driven Vertex Shading should be used for a given shader */
static bool
bi_should_idvs(nir_shader *nir, const struct pan_compile_inputs *inputs)
{
   /* Opt-out */
   if (inputs->no_idvs || bifrost_debug & BIFROST_DBG_NOIDVS)
      return false;

   /* IDVS splits up vertex shaders, not defined on other shader stages */
   if (nir->info.stage != MESA_SHADER_VERTEX)
      return false;

   /* Bifrost cannot write gl_PointSize during IDVS */
   if ((inputs->arch < 9) &&
       nir->info.outputs_written & VARYING_BIT_PSIZ)
      return false;

   /* Otherwise, IDVS is usually better */
   return true;
}

/* Atomics and memory write on the vertex stage have implementation-defined
 * behaviors on how many invocations will happen. However for some reasons,
 * atomic counters on GL/GLES specs are quite ambigous here and even have tests
 * counting how many invocations have been made on VS.... This pass detects
 * atomics that result in a direct store output of one specific IDVS stage
 * and ensure it's only executed for said stage.
 *
 * This allows
 * "dEQP-GLES31.functional.shaders.opaque_type_indexing.atomic_counter.*" to
 * pass under ANGLE.
 * TODO: We should fix the tests and fix ANGLE too since VS atomics are not yet
 *       enabled for panvk (even though they should be).  This pass is only here
 *       to pass a couple tests and breaks if any operation is inserted between
 *       the atomic operation and the varying store.
 */

/* LOCAL (Valkyrie, vertexPipelineStoresAndAtomics on v9): every memory write
 * of an IDVS vertex shader, not only atomics, runs in one IDVS stage. The
 * position stage runs for every vertex the draw references; the varying stage
 * runs only for vertices of primitives that survive culling (and not at all
 * without a fragment shader), so a write left in both stages runs twice and a
 * write left in the varying stage only can be lost. Plain stores and image
 * stores always go to the position stage. Atomics too, except when their
 * result only feeds varyings (the GLES atomic_counter case above), where
 * upstream's choice is kept. An atomic whose result feeds both kinds of
 * outputs runs in the position stage only and its result is undefined in the
 * varying stage (no double count, which is what the memory side sees).
 */
static bool
bifrost_vs_intrinsic_writes_memory(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_store_global:
   case nir_intrinsic_image_store:
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_global_atomic:
   case nir_intrinsic_global_atomic_swap:
   case nir_intrinsic_image_atomic:
   case nir_intrinsic_image_atomic_swap:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
      return true;
   default:
      return false;
   }
}

/* LOCAL (Valkyrie, RP4-71 M2): the outputs a memory op's result reaches,
 * following ALU and phi chains (the GS rasterization shader of libpoly
 * selects its vertex's outputs with bcsel/phi before store_output, so a GS
 * atomic counter result never feeds store_output directly). Any other use
 * (a condition, an address, a memory op) adds
 * VA_SHADER_OUTPUT_POSITION_BIT, which keeps the op in the position stage.
 */
static unsigned
bifrost_vs_result_output_mask(nir_def *def, unsigned depth)
{
   if (depth > 8)
      return VA_SHADER_OUTPUT_POSITION_BIT;

   unsigned mask = 0;
   nir_foreach_use_including_if(use, def) {
      if (nir_src_is_if(use))
         return VA_SHADER_OUTPUT_POSITION_BIT;

      nir_instr *parent = nir_src_use_instr(use);
      switch (parent->type) {
      case nir_instr_type_alu: {
         nir_alu_instr *alu = nir_instr_as_alu(parent);
         if (strstr(nir_op_infos[alu->op].name, "csel") &&
             use == &alu->src[0].src)
            return VA_SHADER_OUTPUT_POSITION_BIT;
         mask |= bifrost_vs_result_output_mask(&alu->def, depth + 1);
         break;
      }
      case nir_instr_type_phi:
         mask |= bifrost_vs_result_output_mask(
            &nir_instr_as_phi(parent)->def, depth + 1);
         break;
      case nir_instr_type_intrinsic: {
         nir_intrinsic_instr *p = nir_instr_as_intrinsic(parent);
         if ((p->intrinsic != nir_intrinsic_store_output &&
              p->intrinsic != nir_intrinsic_store_per_view_output) ||
             use != &p->src[0])
            return VA_SHADER_OUTPUT_POSITION_BIT;
         nir_io_semantics sem = nir_intrinsic_io_semantics(p);
         mask |= BITFIELD_BIT(va_shader_output_from_loc(sem.location));
         break;
      }
      default:
         return VA_SHADER_OUTPUT_POSITION_BIT;
      }

      if (mask & (VA_SHADER_OUTPUT_POSITION_BIT | VA_SHADER_OUTPUT_ATTRIB_BIT))
         return mask;
   }

   return mask;
}

static bool
bifrost_nir_lower_vs_atomics_impl(nir_builder *b, nir_intrinsic_instr *intr,
                                  UNUSED void *data)
{
   if (!bifrost_vs_intrinsic_writes_memory(intr->intrinsic))
      return false;

   const bool has_dest = nir_intrinsic_infos[intr->intrinsic].has_dest;
   unsigned output_mask = 0;

   if (has_dest)
      output_mask = bifrost_vs_result_output_mask(&intr->def, 0);

   /* Only an atomic whose result goes to varyings and nowhere else in the
    * position/attribute outputs stays in the varying stage; everything else
    * runs in the position stage. */
   if (!(output_mask & VA_SHADER_OUTPUT_VARY_BIT) ||
       (output_mask &
        (VA_SHADER_OUTPUT_POSITION_BIT | VA_SHADER_OUTPUT_ATTRIB_BIT)))
      output_mask = VA_SHADER_OUTPUT_POSITION_BIT;
   else
      output_mask = VA_SHADER_OUTPUT_VARY_BIT;

   b->cursor = nir_before_instr(&intr->instr);

   nir_def *shader_output = nir_load_shader_output_pan(b);
   nir_push_if(b, nir_i2b(b, nir_iand_imm(b, shader_output, output_mask)));
   nir_instr *new_instr = nir_instr_clone(b->shader, &intr->instr);
   nir_intrinsic_instr *new_intr = nir_instr_as_intrinsic(new_instr);
   nir_builder_instr_insert(b, new_instr);
   nir_pop_if(b, NULL);

   if (has_dest) {
      nir_def *res =
         nir_undef(b, intr->def.num_components, intr->def.bit_size);
      res = nir_if_phi(b, &new_intr->def, res);
      nir_def_replace(&intr->def, res);
   } else {
      nir_instr_remove(&intr->instr);
   }

   return true;
}

static bool
bifrost_nir_lower_vs_atomics(nir_shader *shader)
{
   assert(shader->info.stage == MESA_SHADER_VERTEX);

   /* The GS rasterization shader of libpoly still keeps its outputs in
    * temporaries here: make the result -> output chains SSA. */
   NIR_PASS(_, shader, nir_lower_global_vars_to_local);
   NIR_PASS(_, shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, shader, nir_opt_copy_prop);
   NIR_PASS(_, shader, nir_opt_constant_folding);
   NIR_PASS(_, shader, nir_opt_dce);
   return nir_shader_intrinsics_pass(shader, bifrost_nir_lower_vs_atomics_impl,
                                     nir_metadata_none, NULL);
}

/* This creates the inital rough shape of a unified IDVS shader:
 *
 * %0 = @load_shader_output_pan
 * if %0 & VA_SHADER_OUTPUT_POSITON_BIT {
 *    <substituted copy of input impl>
 * }
 * if %0 & VA_SHADER_OUTPUT_ATTRIB_BIT {
 *    <substituted copy of input impl>
 * }
 * if %0 & VA_SHADER_OUTPUT_VARY_BIT {
 *    <substituted copy of input impl>
 * }
 *
 * It needs to be followed by other passes for cleaning up.
 */
static bool
bifrost_make_unified_idvs_shader(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);

   nir_cf_list old_blocks;
   nir_cf_extract(&old_blocks, nir_before_impl(impl), nir_after_impl(impl));

   /* Make a new main block. */
   nir_cf_node_insert_begin(&impl->body, &nir_block_create(impl)->cf_node);

   nir_builder builder = nir_builder_create(impl);
   nir_builder *b = &builder;
   b->cursor = nir_before_impl(impl);
   nir_def *shader_output = nir_load_shader_output_pan(b);

   nir_block *out_blocks[VA_SHADER_OUTPUT_COUNT] = {NULL};

   for (enum va_shader_output out = 0; out < VA_SHADER_OUTPUT_COUNT; ++out) {
      nir_def *cond =
         nir_i2b(b, nir_iand_imm(b, shader_output, BITFIELD_BIT(out)));
      nir_if *nif = nir_push_if(b, cond);
      nir_cf_list_clone_and_reinsert(&old_blocks, &nif->cf_node, b->cursor,
                                     NULL);
      nir_pop_if(b, NULL);

      out_blocks[out] = nir_if_first_then_block(nif);
   }

   /* After messing around with the CFG, reindex blocks. */
   nir_index_blocks(impl);

   /* This is more or less what nir_inline_sysval does, except that it uses a
    * different constant depending on which of the out_blocks the intrinsic
    * instruction is in.
    */
   for (enum va_shader_output out = 0; out < VA_SHADER_OUTPUT_COUNT; ++out) {
      nir_block *out_block = out_blocks[out];
      assert(out_block);

      nir_foreach_block_in_cf_node_safe(block, &out_block->cf_node) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_shader_output_pan)
               continue;

            b->cursor = nir_before_instr(&intr->instr);
            nir_def_replace(&intr->def, nir_imm_intN_t(b, BITFIELD_BIT(out),
                                                       intr->def.bit_size));
         }
      }
   }

   nir_progress(true, impl, nir_metadata_none);

   return true;
}

static void
bifrost_handle_unified_idvs_shader(nir_shader *nir)
{
   NIR_PASS(_, nir, bifrost_make_unified_idvs_shader);

   /* Clean up from specializing inside the previous pass. */
   bool progress = true;
   while (progress) {
      progress = false;
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_cse);
   }

   /* Hoist common values before the predicated blocks. */
   NIR_PASS(_, nir, nir_opt_gcm, true);
}

static const char *
idvs_variant_suffix(enum bi_idvs_mode idvs)
{
   switch (idvs) {
   case BI_IDVS_VARYING:
      return "_var";
   case BI_IDVS_POSITION:
      return "_pos";
   case BI_IDVS_ALL:
      return "_all";
   case BI_IDVS_NONE:
      return "";
   default:
      return "invalid";
   }
}

static void
bifrost_dump_shader(nir_shader *nir, unsigned arch,
                    struct util_dynarray *binary, enum bi_idvs_mode idvs,
                    uint32_t offset, uint32_t size)
{
   const char *dump_dir = os_get_option_secure("BIFROST_MESA_DUMP_DIR");
   if (dump_dir == NULL)
      return;

   struct stat statbuf;
   if (stat(dump_dir, &statbuf) != 0) {
      int err = errno;
      if (err == ENOENT) {
         fprintf(stderr, "PAN: Directory %s does not exist, creating\n",
                 dump_dir);
         if (mkdir(dump_dir, 0755) != 0) {
            fprintf(stderr, "PAN: Failed to create directory %s\n", dump_dir);
            return;
         }
      } else {
         fprintf(stderr, "PAN: Error opening %s: %s\n", dump_dir,
                 strerror(err));
         return;
      }
   } else if (!S_ISDIR(statbuf.st_mode)) {
      fprintf(stderr, "PAN: %s exists, but is not a directory\n", dump_dir);
      return;
   }

   bool has_src_blake3 = false;
   for (uint32_t i = 0; i < BLAKE3_OUT_LEN && !has_src_blake3; ++i)
      has_src_blake3 |= nir->info.source_blake3[i] != 0;

   /* Only shaders with a unique source identifier can be dumped. */
   if (!has_src_blake3) {
      fprintf(
         stderr,
         "Warning: Skip dump of shader %s (stage=%s) without source hash\n",
         nir->info.name ?: "<unnamed>",
         _mesa_shader_stage_to_abbrev(nir->info.stage));
      return;
   }

   const char *id = NULL;
   char blake3_str[BLAKE3_HEX_LEN] = {0};
   _mesa_blake3_format(blake3_str, nir->info.source_blake3);
   id = &blake3_str[0];

   char path[PATH_MAX + 1] = {0};
   snprintf(path, sizeof(path), "%s/%s.%s%s.bin", dump_dir, id,
            _mesa_shader_stage_to_file_ext(nir->info.stage),
            idvs_variant_suffix(idvs));

   FILE *dump_stream = fopen(path, "w");

   unsigned written = 0;
   if (dump_stream) {
      char* ptr = ((char*)binary->data) + offset;
      written = fwrite(ptr, sizeof(char), size, dump_stream);
   }

   if (written == size) {
      fprintf(stderr, "PAN: Dumped shader %s to %s\n",
              nir->info.name ?: "<unnamed>", path);
   } else {
      fprintf(stderr, "PAN: Failed to dump %s to %s\n",
              nir->info.name ?: "<unnamed>", path);
   }

   if (dump_stream)
      fclose(dump_stream);

   /* Dump the disassembly */
   snprintf(path, sizeof(path), "%s/%s.%s%s.s", dump_dir, id,
            _mesa_shader_stage_to_file_ext(nir->info.stage),
            idvs_variant_suffix(idvs));
   dump_stream = fopen(path, "w");

   if (dump_stream) {
      pan_disassemble_bi(dump_stream, binary->data + offset, size, arch, true);
   } else {
      fprintf(stderr, "PAN: Failed to dump %s disassembly to %s\n",
              nir->info.name ?: "<unnamed>", path);
   }

   if (dump_stream)
      fclose(dump_stream);
}

static void
kraid_compile_variant(nir_shader *nir,
                      const struct pan_compile_inputs *inputs,
                      struct util_dynarray *binary,
                      struct pan_shader_info *info,
                      enum kraid_idvs_mode idvs)
{
   unsigned offset = binary->size;
   if ((offset == 0) && (idvs == KRAID_IDVS_VARYING))
      return;

   nir_shader *clone = NULL;

   /* Specialize IDVS variant */
   if (idvs == KRAID_IDVS_POSITION || idvs == KRAID_IDVS_VARYING) {
      /* Specializing shaders for IDVS is destructive, so we need to clone.
       * However, the last (second) IDVS shader does not need to be preserved so
       * we can skip cloning that one.
       */
      if (offset == 0)
         clone = nir = nir_shader_clone(NULL, nir);

      uint64_t position = VA_SHADER_OUTPUT_POSITION_BIT |
                          VA_SHADER_OUTPUT_ATTRIB_BIT;

      NIR_PASS(_, nir, nir_inline_sysval, nir_intrinsic_load_shader_output_pan,
               (idvs == KRAID_IDVS_POSITION) ? position : VA_SHADER_OUTPUT_VARY_BIT);

      /* After specializing, clean up the mess */
      bool progress = true;
      while (progress) {
         progress = false;

         NIR_PASS(progress, nir, nir_opt_constant_folding);
         NIR_PASS(progress, nir, nir_opt_dce);
         NIR_PASS(progress, nir, nir_opt_dead_cf);
         NIR_PASS(progress, nir, nir_opt_cse);
      }
   }

#ifdef WITH_PANFROST_RUST
      kraid_compile_nir(nir, inputs, binary, info, idvs);
#else
      UNREACHABLE("Must have rust enabled");
#endif

   if (idvs == KRAID_IDVS_VARYING) {
      info->vs.secondary_enable = (binary->size > offset);
      info->vs.secondary_offset = offset;
   } else {
      assert(offset == 0);
   }

   ralloc_free(clone);
}

void
bifrost_compile_shader_nir(nir_shader *nir,
                           const struct pan_compile_inputs *inputs,
                           struct util_dynarray *binary,
                           struct pan_shader_info *info)
{
   MESA_TRACE_FUNC();

   bifrost_init_debug_options();

   unsigned arch = inputs->arch;

   /* Apply special transformation to IDVS_ALL shaders before late
    * optimization loop. */
   if (nir->info.stage == MESA_SHADER_VERTEX && info->vs.idvs &&
       (arch >= 12)) {
      bifrost_handle_unified_idvs_shader(nir);
   }

   bi_optimize_late(nir, arch, info);

   /* Lower constants to scalar but then immediately fold so we get minimum-
    * width vectors instead of scalars
    */
   NIR_PASS(_, nir, nir_lower_load_const_to_scalar);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_lower_phis_to_scalar, bi_vectorize_filter, &arch);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);

   info->tls_size = nir->scratch_size;
   info->stage = nir->info.stage;
   info->fau.max = PAN_MAX_PUSH;
   info->fau.reserved = inputs->fau.reserved;
   info->fau.count = inputs->fau.reserved;

   if (bi_use_kraid(nir, arch)) {
      if (inputs->fau.pushable_ubos) {
         /* We can't push if there's a driver-reserved range */
         assert(inputs->fau.reserved == 0);
         NIR_PASS(_, nir, pan_nir_opt_push_ubo, inputs->fau.pushable_ubos,
                  &info->fau, &info->ubo_mask);
      }

      if (nir->info.stage == MESA_SHADER_VERTEX && info->vs.idvs) {
         /* On 5th Gen, IDVS is only in one binary */
         if (arch >= 12)
            kraid_compile_variant(nir, inputs, binary, info, KRAID_IDVS_ALL);
         else {
            kraid_compile_variant(nir, inputs, binary, info, KRAID_IDVS_POSITION);
            kraid_compile_variant(nir, inputs, binary, info, KRAID_IDVS_VARYING);
         }
      } else {
         kraid_compile_variant(nir, inputs, binary, info, KRAID_IDVS_NONE);
      }
   } else if (nir->info.stage == MESA_SHADER_VERTEX && info->vs.idvs) {
      /* On 5th Gen, IDVS is only in one binary */
      if (arch >= 12)
         bi_compile_variant(nir, inputs, binary, info, BI_IDVS_ALL);
      else {
         bi_compile_variant(nir, inputs, binary, info, BI_IDVS_POSITION);
         bi_compile_variant(nir, inputs, binary, info, BI_IDVS_VARYING);
      }
   } else {
      bi_compile_variant(nir, inputs, binary, info, BI_IDVS_NONE);
   }

   /* Based on the provided info, dump the binary/-ies. */
   if (info->stage == MESA_SHADER_VERTEX && info->vs.idvs) {
      enum bi_idvs_mode mode =
         arch >= 12 ? BI_IDVS_ALL : BI_IDVS_POSITION;
      uint32_t size_prim = info->vs.secondary_offset ?: binary->size;
      bifrost_dump_shader(nir, arch, binary, mode, 0, size_prim);
      if (info->vs.secondary_enable && mode != BI_IDVS_ALL) {
         uint32_t offs = info->vs.secondary_offset;
         uint32_t size_sec = binary->size - offs;
         bifrost_dump_shader(nir, arch, binary, BI_IDVS_VARYING, offs,
                             size_sec);
      }
   } else {
      bifrost_dump_shader(nir, arch, binary, BI_IDVS_NONE, 0, binary->size);
   }

   info->ubo_mask &= (1 << nir->info.num_ubos) - 1;
}
