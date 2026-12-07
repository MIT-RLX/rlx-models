/* QEMU plugin: instructions executed per translation block, the hottest printed at exit as
   `HOT <vaddr> <insns>` (map them to source with addr2line on a build with line tables). */
#include <qemu-plugin.h>
#include <glib.h>
#include <inttypes.h>
#include <stdio.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;

typedef struct { uint64_t vaddr, insns, execs; } Block;
static GHashTable *blocks;

static void tb_exec(unsigned int cpu, void *udata) {
    Block *b = udata;
    b->execs++;
}

static void tb_trans(struct qemu_plugin_tb *tb, void *udata) {
    uint64_t pc = qemu_plugin_tb_vaddr(tb);
    Block *b = g_hash_table_lookup(blocks, &pc);
    if (!b) {
        b = g_new0(Block, 1);
        b->vaddr = pc;
        b->insns = qemu_plugin_tb_n_insns(tb);
        g_hash_table_insert(blocks, &b->vaddr, b);
    }
    qemu_plugin_register_vcpu_tb_exec_cb(tb, tb_exec, QEMU_PLUGIN_CB_NO_REGS, b);
}

static gint by_cost(gconstpointer a, gconstpointer b) {
    const Block *x = a, *y = b;
    uint64_t cx = x->insns * x->execs, cy = y->insns * y->execs;
    return cx < cy ? 1 : cx > cy ? -1 : 0;
}

static void at_exit(void *p) {
    GList *l = g_list_sort(g_hash_table_get_values(blocks), by_cost);
    int n = 0;
    for (GList *it = l; it && n < 40; it = it->next, n++) {
        Block *b = it->data;
        fprintf(stderr, "HOT 0x%" PRIx64 " %" PRIu64 "\n", b->vaddr, b->insns * b->execs);
    }
}

QEMU_PLUGIN_EXPORT int qemu_plugin_install(qemu_plugin_id_t id, const qemu_info_t *info,
                                           int argc, char **argv) {
    blocks = g_hash_table_new(g_int64_hash, g_int64_equal);
    qemu_plugin_register_vcpu_tb_trans_cb(id, tb_trans, NULL);
    qemu_plugin_register_atexit_cb(id, at_exit, NULL);
    return 0;
}
