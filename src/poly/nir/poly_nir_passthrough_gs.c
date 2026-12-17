/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#include "util/bitscan.h"
#include "poly_nir.h"
#include "nir.h"
#include "nir_builder.h"
#include "nir_xfb_info.h"
#include "shader_enums.h"

void
poly_nir_passthrough_gs(nir_builder *b, const void *key_)
{
   nir_shader *s = b->shader;
   const struct poly_passthrough_gs_key *key = key_;
   assert(key->prim == u_decomposed_prim(key->prim));
   assert(key->prim != MESA_PRIM_PATCHES && "tessellation consumes patches");

   enum mesa_prim out;
   /* LOCAL (Valkyrie, RP4-90) */
   const bool poly_mode = key->polygon_mode != 0;
   assert(!poly_mode || key->prim == MESA_PRIM_TRIANGLES);
   if (poly_mode)
      out = key->polygon_mode == 2 ? MESA_PRIM_POINTS : MESA_PRIM_LINE_STRIP;
   else if (key->prim == MESA_PRIM_POINTS)
      out = MESA_PRIM_POINTS;
   else if (u_reduced_prim(key->prim) == MESA_PRIM_LINES)
      out = MESA_PRIM_LINE_STRIP;
   else
      out = MESA_PRIM_TRIANGLE_STRIP;

#if 0
   assert((key->outputs &
           (VARYING_BIT_BOUNDING_BOX0 | VARYING_BIT_BOUNDING_BOX1)) == 0 &&
          "cull distance lowering not run yet");
#endif
   /* XXX: need rework of preprocess_nir */
   uint64_t outputs =
      key->outputs & ~(VARYING_BIT_BOUNDING_BOX0 | VARYING_BIT_BOUNDING_BOX1);

   s->info.outputs_written = s->info.inputs_read = outputs;
   s->info.clip_distance_array_size = key->clip_distance_array_size;
   s->info.cull_distance_array_size = key->cull_distance_array_size;
   s->info.stage = MESA_SHADER_GEOMETRY;
   s->info.gs.input_primitive = key->prim;
   s->info.gs.output_primitive = out;
   s->info.gs.vertices_in = mesa_vertices_per_prim(key->prim);
   s->info.gs.vertices_out = poly_mode ? (key->polygon_mode == 2 ? 3 : 4)
                                       : mesa_vertices_per_prim(out);
   s->info.gs.invocations = 1;
   s->info.gs.active_stream_mask = 1;

   if (key->xfb_info.output_count) {
      size_t size = nir_xfb_info_size(key->xfb_info.output_count);
      s->xfb_info = ralloc_memdup(s, &key->xfb_info, size);
      s->info.has_transform_feedback_varyings = true;
      memcpy(s->info.xfb_stride, key->xfb_stride, sizeof(key->xfb_stride));
   }

   unsigned int start_vert = key->prim == MESA_PRIM_LINES_ADJACENCY ? 1 : 0;
   unsigned int step = key->prim == MESA_PRIM_TRIANGLES_ADJACENCY ? 2 : 1;

   nir_def *zero = nir_imm_int(b, 0);
   nir_def *one = nir_imm_int(b, 1);

   /* LOCAL (Valkyrie, RP4-90): face culling for polygon mode. The sign of
    * det(x, y, w) of the clip-space positions is the winding of the
    * projected triangle (homogeneous rasterization, valid without dividing
    * by w); the driver maps cullMode/frontFace/viewport flip to signs. */
   nir_def *cull = NULL;
   if (poly_mode && key->cull_det) {
      nir_io_semantics psem = {.location = VARYING_SLOT_POS, .num_slots = 1};
      nir_def *p[3];
      for (unsigned v = 0; v < 3; v++) {
         p[v] = nir_load_per_vertex_input(b, 4, 32, nir_imm_int(b, v), zero,
                                          .io_semantics = psem,
                                          .dest_type = nir_type_float32);
      }
#define PC(v, c) nir_channel(b, p[v], c)
      nir_def *det = nir_fadd(
         b,
         nir_fsub(b,
                  nir_fmul(b, PC(0, 0),
                           nir_fsub(b, nir_fmul(b, PC(1, 1), PC(2, 3)),
                                    nir_fmul(b, PC(2, 1), PC(1, 3)))),
                  nir_fmul(b, PC(0, 1),
                           nir_fsub(b, nir_fmul(b, PC(1, 0), PC(2, 3)),
                                    nir_fmul(b, PC(2, 0), PC(1, 3))))),
         nir_fmul(b, PC(0, 3),
                  nir_fsub(b, nir_fmul(b, PC(1, 0), PC(2, 1)),
                           nir_fmul(b, PC(2, 0), PC(1, 1)))));
#undef PC
      cull = nir_imm_false(b);
      if (key->cull_det & 1)
         cull = nir_ior(b, cull, nir_flt(b, nir_imm_float(b, 0.0), det));
      if (key->cull_det & 2)
         cull = nir_ior(b, cull, nir_flt(b, det, nir_imm_float(b, 0.0)));
      /* A culled triangle still emits its vertices (no control flow keeps
       * the GS shape static: no index buffer from the heap), with w = NaN,
       * which the rasterizer drops (as libpoly does for other streams). */
   }

   for (unsigned i = 0; i < s->info.gs.vertices_out; ++i) {
      /* Line mode closes the strip: v0 v1 v2 v0. */
      nir_def *vertex =
         nir_imm_int(b, poly_mode ? (i % 3) : start_vert + (i * step));

      /* Copy inputs to outputs. */
      u_foreach_bit64(loc, outputs) {
         unsigned adjusted_loc = loc;
         nir_def *offset = zero;
         unsigned num_slots = 1;
         unsigned comps = key->output_components[loc];

         /* We use combined, compact clip/cull */
         if (loc == VARYING_SLOT_CLIP_DIST1 || loc == VARYING_SLOT_CULL_DIST1) {
            adjusted_loc--;
            offset = one;
         }

         if (adjusted_loc == VARYING_SLOT_CLIP_DIST0 ||
             adjusted_loc == VARYING_SLOT_CULL_DIST0) {
            num_slots =
               key->cull_distance_array_size + key->clip_distance_array_size;

            if (loc > adjusted_loc)
               comps = num_slots - 4;
            else
               comps = MIN2(num_slots, 4);
         }

         nir_io_semantics sem = {
            .location = adjusted_loc,
            .num_slots = num_slots,
         };

         nir_alu_type type = key->output_types[loc];
         unsigned bit_size = nir_alu_type_get_type_size(type);

         nir_def *val = nir_load_per_vertex_input(b, comps, bit_size, vertex,
                                                  offset,
                                                  .io_semantics = sem,
                                                  .dest_type = type);

         for (unsigned c = 0; c < comps; ++c) {
            nir_def *chan = nir_channel(b, val, c);
            if (cull && loc == VARYING_SLOT_POS && c == 3)
               chan = nir_bcsel(b, cull, nir_imm_intN_t(b, 0x7fc00000, bit_size),
                                chan);
            nir_store_output(b, chan, offset,
                             .io_semantics = sem,
                             .src_type = type,
                             .component = c);
         }
      }

      nir_emit_vertex(b, 0);
   }

}
