/*
 * LOCAL (Valkyrie, RP4-96 debug): see panvk_valk_snap.h.
 * SPDX-License-Identifier: MIT
 */
#include "panvk_valk_snap.h"

#include <inttypes.h>
#include <stdio.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "genxml/decode.h"
#include "util/rb_tree.h"
#include "util/u_atomic.h"
#include "util/simple_mtx.h"
#include "util/macros.h"

struct valk_ev {
   uint64_t seq;
   uint64_t va;
   uint64_t size;
   const void *pool;
   const char *label;
   uint32_t tid;
   uint16_t type;
   uint16_t aux;
};

#define VALK_BO_RING (1u << 16)
#define VALK_ALLOC_RING (1u << 19)
static struct valk_ev valk_bo_ring[VALK_BO_RING];
static struct valk_ev valk_alloc_ring[VALK_ALLOC_RING];
static uint64_t valk_seq, valk_bo_head, valk_alloc_head;

static const char *const valk_ev_names[] = {
   "?", "BO_NEW", "BO_FREE", "MEM_NEW", "MEM_FREE",
   "BACKING", "RETURN", "ALLOC", "SUBMIT",
};

void
valk_ev_log_(unsigned type, uint64_t va, uint64_t size, const void *pool,
             unsigned aux, const char *label)
{
   bool alloc = type == VEV_ALLOC;
   uint64_t idx = p_atomic_inc_return(alloc ? &valk_alloc_head : &valk_bo_head) - 1;
   struct valk_ev *e = alloc ? &valk_alloc_ring[idx & (VALK_ALLOC_RING - 1)]
                             : &valk_bo_ring[idx & (VALK_BO_RING - 1)];
   e->seq = 0;
   e->va = va;
   e->size = size;
   e->pool = pool;
   e->label = label;
   e->tid = (uint32_t)syscall(SYS_gettid);
   e->type = type;
   e->aux = aux;
   __atomic_store_n(&e->seq, p_atomic_inc_return(&valk_seq), __ATOMIC_RELEASE);
}

static bool
valk_overlaps(const struct valk_ev *e, uint64_t va, uint64_t len)
{
   uint64_t sz = e->size ? e->size : 1;
   return e->seq && e->va < va + len && va < e->va + sz;
}

static void
valk_ev_print(const char *pfx, const struct valk_ev *e)
{
   fprintf(stderr,
           "valk-own: %s seq %" PRIu64 " %-8s va 0x%" PRIx64 " size 0x%" PRIx64
           " pool %p aux %u tid %u %s\n",
           pfx, e->seq, valk_ev_names[e->type < 9 ? e->type : 0], e->va,
           e->size, e->pool, e->aux, e->tid, e->label ? e->label : "");
}

void
valk_ev_report(uint64_t va, uint64_t len)
{
   uint64_t bo_head = p_atomic_read(&valk_bo_head);
   uint64_t al_head = p_atomic_read(&valk_alloc_head);
   unsigned n = 0;

   fprintf(stderr,
           "valk-own: --- range 0x%" PRIx64 "+0x%" PRIx64
           " (now seq %" PRIu64 ", bo events %" PRIu64 ", allocs %" PRIu64 ")\n",
           va, len, p_atomic_read(&valk_seq), bo_head, al_head);

   uint64_t bo_lo = bo_head > VALK_BO_RING ? bo_head - VALK_BO_RING : 0;
   for (uint64_t i = bo_head; i-- > bo_lo && n < 48;) {
      const struct valk_ev *e = &valk_bo_ring[i & (VALK_BO_RING - 1)];
      if (e->type != VEV_SUBMIT && valk_overlaps(e, va, len)) {
         valk_ev_print("bo   ", e);
         n++;
      }
   }

   n = 0;
   uint64_t al_lo = al_head > VALK_ALLOC_RING ? al_head - VALK_ALLOC_RING : 0;
   for (uint64_t i = al_head; i-- > al_lo && n < 24;) {
      const struct valk_ev *e = &valk_alloc_ring[i & (VALK_ALLOC_RING - 1)];
      if (!valk_overlaps(e, va, len))
         continue;
      /* Has this pool given the containing BO back since? */
      uint64_t ret_seq = 0;
      for (uint64_t j = bo_head; j-- > bo_lo;) {
         const struct valk_ev *r = &valk_bo_ring[j & (VALK_BO_RING - 1)];
         if (r->seq <= e->seq)
            break;
         if (r->type == VEV_RETURN && r->pool == e->pool &&
             r->va <= e->va && e->va < r->va + r->size)
            ret_seq = r->seq;
      }
      char pfx[64];
      if (ret_seq)
         snprintf(pfx, sizeof(pfx), "alloc returned@%" PRIu64, ret_seq);
      else
         snprintf(pfx, sizeof(pfx), "alloc LIVE");
      valk_ev_print(pfx, e);
      n++;
   }

   /* The last submits, to map pools to command buffers and batches. */
   n = 0;
   for (uint64_t i = bo_head; i-- > bo_lo && n < 6;) {
      const struct valk_ev *e = &valk_bo_ring[i & (VALK_BO_RING - 1)];
      if (e->seq && e->type == VEV_SUBMIT) {
         valk_ev_print("submit", e);
         n++;
      }
   }
   fflush(stderr);
}

static int
valk_cmp_key(const struct rb_node *lhs, const void *key)
{
   const struct pandecode_mapped_memory *mem =
      rb_node_data(struct pandecode_mapped_memory, lhs, node);
   uint64_t gpu_va = *(const uint64_t *)key;

   if (mem->gpu_va <= gpu_va && gpu_va < mem->gpu_va + mem->length)
      return 0;
   return mem->gpu_va < gpu_va ? -1 : 1;
}

const void *
valk_snap_lookup(struct pandecode_context *ctx, uint64_t va, uint64_t *map_va,
                 size_t *map_len)
{
   struct rb_node *node = rb_tree_search(&ctx->mmap_tree, &va, valk_cmp_key);
   if (!node)
      return NULL;
   const struct pandecode_mapped_memory *mem =
      rb_node_data(struct pandecode_mapped_memory, node, node);
   if (!mem->addr)
      return NULL;
   *map_va = mem->gpu_va;
   *map_len = mem->length;
   return mem->addr;
}

void
valk_snap_search(struct pandecode_context *ctx, const void *pat, size_t len,
                 uint64_t skip_va, unsigned max)
{
   unsigned n = 0, maps = 0;
   uint64_t bytes = 0;

   rb_tree_foreach(struct pandecode_mapped_memory, mem, &ctx->mmap_tree, node) {
      if (!mem->addr || mem->length < len)
         continue;
      maps++;
      bytes += mem->length;
      const uint8_t *p = mem->addr, *end = p + mem->length - len + 1;
      while (p < end) {
         const uint8_t *hit = memmem(p, end - p + len - 1, pat, len);
         if (!hit)
            break;
         uint64_t hva = mem->gpu_va + (hit - (const uint8_t *)mem->addr);
         if (hva != skip_va) {
            fprintf(stderr, "valk-match: 0x%" PRIx64 " in %s 0x%" PRIx64 "+0x%zx\n",
                    hva, mem->name, mem->gpu_va, mem->length);
            if (++n >= max)
               goto out;
         }
         p = hit + 1;
      }
   }
out:
   fprintf(stderr, "valk-match: %u matches (searched %u host-mapped ranges, %" PRIu64 " bytes)\n",
           n, maps, bytes);
   fflush(stderr);
}

void
valk_snap_page_alias(struct pandecode_context *ctx, uint64_t page_va)
{
   uint64_t mva;
   size_t mlen;
   const uint8_t *base = valk_snap_lookup(ctx, page_va, &mva, &mlen);
   unsigned n = 0;

   if (!base || page_va + 4096 > mva + mlen)
      return;
   const uint8_t *page = base + (page_va - mva);

   rb_tree_foreach(struct pandecode_mapped_memory, mem, &ctx->mmap_tree, node) {
      if (!mem->addr)
         continue;
      for (size_t off = 0; off + 4096 <= mem->length; off += 4096) {
         uint64_t va = mem->gpu_va + off;
         if (va == page_va)
            continue;
         const uint8_t *q = (const uint8_t *)mem->addr + off;
         if (!memcmp(q, page, 64) && !memcmp(q, page, 4096)) {
            fprintf(stderr, "valk-alias: page 0x%" PRIx64 " (host %p) == page 0x%" PRIx64
                    " (%s, host %p)\n", page_va, (const void *)page, va, mem->name,
                    (const void *)q);
            if (++n >= 8)
               goto out;
         }
      }
   }
out:
   fprintf(stderr, "valk-alias: %u identical pages for 0x%" PRIx64 "\n", n, page_va);
   fflush(stderr);
}

void
valk_snap_hexdump(const char *tag, uint64_t va, const void *p, size_t len)
{
   const uint8_t *b = p;
   for (size_t i = 0; i < len; i += 16) {
      fprintf(stderr, "valk-hex %s %" PRIx64 ":", tag, va + i);
      for (size_t j = i; j < i + 16 && j < len; j++)
         fprintf(stderr, " %02x", b[j]);
      fprintf(stderr, "\n");
   }
}

static uint64_t valk_low_maps, valk_all_maps;

/* Live driver BO CPU mappings. */
#define VALK_REG_MAX 32768
static struct {
   uintptr_t host;
   uint64_t size, dev_va;
   const char *label;
} valk_reg[VALK_REG_MAX];
static unsigned valk_reg_n;
static simple_mtx_t valk_reg_lock = SIMPLE_MTX_INITIALIZER;

void
valk_host_map_drop(const void *host)
{
   if (!host)
      return;
   simple_mtx_lock(&valk_reg_lock);
   for (unsigned i = 0; i < valk_reg_n; i++) {
      if (valk_reg[i].host == (uintptr_t)host) {
         valk_reg[i] = valk_reg[--valk_reg_n];
         break;
      }
   }
   simple_mtx_unlock(&valk_reg_lock);
}

struct valk_maprange {
   unsigned long a, b;
   bool drm;
   char desc[96];
};

/* Check every live driver BO CPU mapping against /proc/self/maps: each must
 * still be a /dev/dri mapping. Returns the number replaced. */
unsigned
valk_mapcheck(const char *why)
{
   static struct valk_maprange r[16384];
   unsigned nr = 0, bad = 0;
   char line[512];
   FILE *f = fopen("/proc/self/maps", "r");
   if (!f)
      return 0;
   while (nr < ARRAY_SIZE(r) && fgets(line, sizeof(line), f)) {
      if (sscanf(line, "%lx-%lx", &r[nr].a, &r[nr].b) != 2)
         continue;
      r[nr].drm = strstr(line, "/dev/dri") != NULL;
      line[strcspn(line, "\n")] = 0;
      snprintf(r[nr].desc, sizeof(r[nr].desc), "%s", line);
      nr++;
   }
   fclose(f);

   simple_mtx_lock(&valk_reg_lock);
   for (unsigned i = 0; i < valk_reg_n; i++) {
      uintptr_t h = valk_reg[i].host, e = h + valk_reg[i].size;
      for (unsigned j = 0; j < nr; j++) {
         if (r[j].b <= h || r[j].a >= e || r[j].drm)
            continue;
         if (bad++ < 16)
            fprintf(stderr, "valk-mapcheck: %s: BO 0x%" PRIx64 " (%s) host 0x%lx+0x%" PRIx64
                    "%s is no longer a DRM mapping: %s\n", why, valk_reg[i].dev_va,
                    valk_reg[i].label ? valk_reg[i].label : "", (unsigned long)h,
                    valk_reg[i].size, h < (1ull << 32) ? " <4G" : "", r[j].desc);
      }
   }
   simple_mtx_unlock(&valk_reg_lock);
   if (bad)
      fprintf(stderr, "valk-mapcheck: CLOBBER %s: %u replaced range(s) over live driver BO mappings\n",
              why, bad);
   fflush(stderr);
   return bad;
}

void
valk_host_map_note(const void *host, uint64_t size, uint64_t dev_va,
                   const char *label)
{
   uint64_t all = p_atomic_inc_return(&valk_all_maps);
   if (host) {
      simple_mtx_lock(&valk_reg_lock);
      if (valk_reg_n < VALK_REG_MAX) {
         valk_reg[valk_reg_n].host = (uintptr_t)host;
         valk_reg[valk_reg_n].size = size;
         valk_reg[valk_reg_n].dev_va = dev_va;
         valk_reg[valk_reg_n].label = label;
         valk_reg_n++;
      }
      simple_mtx_unlock(&valk_reg_lock);
   }
   if (!host || (uintptr_t)host >= (1ull << 32))
      return;
   uint64_t n = p_atomic_inc_return(&valk_low_maps);
   if (n <= 64 || !(n % 256))
      fprintf(stderr, "valk-lowmap: #%" PRIu64 " of %" PRIu64 " driver BO maps below 4 GiB: "
              "host %p+0x%" PRIx64 " (BO 0x%" PRIx64 ", %s)\n", n, all, host, size,
              dev_va, label ? label : "");
}

void
valk_placed_check(const void *host, uint64_t size, uint64_t dev_va)
{
   uintptr_t lo = (uintptr_t)host, hi = lo + size;
   unsigned n = 0, drm = 0;
   char line[512];
   FILE *f = fopen("/proc/self/maps", "r");

   if (!f)
      return;
   while (fgets(line, sizeof(line), f)) {
      unsigned long a, b;
      if (sscanf(line, "%lx-%lx", &a, &b) != 2 || b <= lo || a >= hi)
         continue;
      bool is_drm = strstr(line, "/dev/dri") != NULL;
      drm += is_drm;
      if (n++ < 8 || is_drm)
         fprintf(stderr, "valk-placed: %s target 0x%lx-0x%lx%s (mem 0x%" PRIx64
                 ") overlaps: %s", is_drm ? "CLOBBER" : "ok", (unsigned long)lo,
                 (unsigned long)hi, hi <= (1ull << 32) ? " <4G" : " >=4G", dev_va, line);
   }
   fclose(f);

   simple_mtx_lock(&valk_reg_lock);
   for (unsigned i = 0; i < valk_reg_n; i++) {
      if (valk_reg[i].host < hi && lo < valk_reg[i].host + valk_reg[i].size)
         fprintf(stderr, "valk-placed: CLOBBER target 0x%lx-0x%lx covers live driver BO 0x%"
                 PRIx64 " (%s) host 0x%lx+0x%" PRIx64 "\n", (unsigned long)lo,
                 (unsigned long)hi, valk_reg[i].dev_va,
                 valk_reg[i].label ? valk_reg[i].label : "",
                 (unsigned long)valk_reg[i].host, valk_reg[i].size);
   }
   simple_mtx_unlock(&valk_reg_lock);
   valk_mapcheck("before placed map");

   if (drm)
      fprintf(stderr, "valk-placed: CLOBBER %u DRM mapping(s) replaced by a placed map "
              "of mem 0x%" PRIx64 " at %p+0x%" PRIx64 "\n", drm, dev_va, host, size);
   fflush(stderr);
}
