/*
 * Copyright © 2021 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#ifndef PANVK_BUFFER_VIEW_H
#define PANVK_BUFFER_VIEW_H

#ifndef PAN_ARCH
#error "PAN_ARCH must be defined"
#endif

#include <stdint.h>

#include "panvk_mempool.h"

#include "vk_buffer_view.h"

#include "genxml/gen_macros.h"

struct panvk_buffer_view {
   struct vk_buffer_view vk;

   struct {
#if PAN_ARCH >= 9
      struct mali_buffer_packed buf;
#else
      struct mali_attribute_buffer_packed attrib_buf;
      struct mali_attribute_packed attrib;
#endif
   } descs;
};

#if PAN_ARCH == 9
#include "util/format/u_format.h"

/* LOCAL (Valkyrie, RP4-90): conversion an out-of-range texel buffer read uses
 * under PANVK_DEBUG=dxvk (robustBufferAccess2): CONSTANT zero, alpha 1 when
 * the format has no alpha. Stored in the BUFFER descriptor's dword 6. */
static inline uint32_t
panvk_texel_oob_cvt(enum pipe_format pfmt)
{
   return MALI_CONSTANT << 12 | (util_format_has_alpha(pfmt)
                                    ? MALI_RGB_COMPONENT_ORDER_0000
                                    : MALI_RGB_COMPONENT_ORDER_0001);
}
#endif

VK_DEFINE_NONDISP_HANDLE_CASTS(panvk_buffer_view, vk.base, VkBufferView,
                               VK_OBJECT_TYPE_BUFFER_VIEW)

#endif
