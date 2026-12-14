/* stall_watchdog -- one dump of a process that has stopped making progress.
 *
 * Gap 7.48 in docs/designs/cuda_mapping.md is a launch the command processor
 * never retires. The numbers in that entry come from this file: after
 * STALL_WATCH_SECONDS a watchdog thread signals every thread of the process,
 * each handler records its own backtrace and looks for the Device on its
 * stack, and the watchdog then reads the command processor's queue and ring
 * from the same process. It repeats the read one second later, so a stalled
 * process can be told from a slow one: a stall shows the same tail and the
 * same sequence number at both reads, with a cycle counter that has moved.
 *
 *   gcc -O2 -shared -fPIC -o /tmp/libstall_watch.so ci/stall_watchdog.c -lpthread
 *   LD_PRELOAD=/tmp/libstall_watch.so STALL_WATCH_SECONDS=30 ./bench ... >> run.log 2>&1
 *   python3 ci/symbolize_stall_dump.py /tmp/stall-dump.<pid>
 *
 * The dump goes to <STALL_WATCH_OUT>.<pid>, default /tmp/stall-dump.<pid>, one
 * file per process: the bench forks, and two processes sharing one file would
 * interleave their maps, which describe different address spaces. A run that
 * ends before the bound writes no file.
 *
 * It reads grxgpu's Device, Queue and CommandProcessor by offset because none
 * of them is installed by `make install`. The offsets below are a snapshot of
 * one tree, not an interface, and this file is evidence, not a build
 * dependency: check them with offsetof() against the tree a dump comes from
 * before you trust a read.
 *
 *   Device            +0x08 platform, +0x158 cp_ring_.host_ptr,
 *                     +0x1a0 cp_tail_, +0x1a8 cp_expected_seqnum_
 *   Queue             +0x00 ring_base, +0x08 head_addr, +0x10 cmpl_addr,
 *                     +0x18 ring_log2, +0x1c control, +0x20 tail,
 *                     +0x28 staging, +0x30 head, +0x38 seqnum, +0x40 error
 *   CommandProcessor  queue at +0x18, ctrl at +0x00, cycle at +0x10,
 *                     eng_state_ at +0x124, launch_state_ at +0x128,
 *                     cur_cmd_ at +0x130
 */
#define _GNU_SOURCE
#include <dirent.h>
#include <execinfo.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/ucontext.h>
#include <unistd.h>

/* ----- mapped ranges, filled before any signal --------------------------- */

struct mr { unsigned long s, e; int priv_rw; };
static struct mr mrs[512];
static int nmrs;

static void load_maps(void) {
    nmrs = 0;
    FILE* f = fopen("/proc/self/maps", "r");
    if (!f) return;
    char line[512];
    while (fgets(line, sizeof line, f) && nmrs < 512) {
        unsigned long s, e, off; char perms[8];
        if (sscanf(line, "%lx-%lx %7s %lx", &s, &e, perms, &off) < 4) continue;
        mrs[nmrs].s = s;
        mrs[nmrs].e = e;
        mrs[nmrs].priv_rw = (perms[0] == 'r' && perms[1] == 'w') && !strchr(line, '/');
        nmrs++;
    }
    fclose(f);
}

static int is_priv(unsigned long long p) {
    for (int i = 0; i < nmrs; ++i)
        if (p >= mrs[i].s && p < mrs[i].e) return mrs[i].priv_rw;
    return 0;
}

static int is_mapped(unsigned long long p) {
    for (int i = 0; i < nmrs; ++i)
        if (p >= mrs[i].s && p < mrs[i].e) return 1;
    return 0;
}

/* ----- output, one write at a time --------------------------------------- */

static volatile int lock;
static int out_fd = -1;

static void say(const char* b, int n) {
    if (out_fd < 0) return;
    ssize_t r = write(out_fd, b, n);
    (void)r;
}

static void open_out(void) {
    if (out_fd >= 0) return;
    const char* base = getenv("STALL_WATCH_OUT");
    char path[512];
    if (!base || !base[0]) base = "/tmp/stall-dump";
    snprintf(path, sizeof path, "%s.%d", base, (int)getpid());
    out_fd = open(path, O_WRONLY | O_CREAT | O_APPEND, 0644);
}

static void L(void) { while (__sync_lock_test_and_set(&lock, 1)) { } }
static void U(void) { __sync_lock_release(&lock); }

static volatile int handlers_done;
static volatile unsigned long long dev_addr;
static volatile int dev_tid;

/* ----- the Device on a thread's stack ------------------------------------ */

static int dev_ok(unsigned long long p, unsigned long long* ring,
                  unsigned long long* tail, unsigned long long* exp) {
    if (p < 0x10000ULL || (p & 7)) return 0;
    if (!is_priv(p) || !is_priv(p + 0x1e0)) return 0;
    unsigned long long r = *(volatile unsigned long long*)(p + 0x158);
    unsigned long long t = *(volatile unsigned long long*)(p + 0x1a0);
    unsigned long long e = *(volatile unsigned long long*)(p + 0x1a8);
    if (r < 0x1000ULL || !is_priv(r)) return 0;
    if (e < 1ULL || e > 10000000ULL) return 0;
    if (t % 64 || t / 64 != e) return 0;
    *ring = r; *tail = t; *exp = e;
    return 1;
}

static void handler(int sig, siginfo_t* si, void* uc_) {
    (void)sig; (void)si;
    int tid = (int)syscall(SYS_gettid);
    ucontext_t* uc = (ucontext_t*)uc_;
    unsigned long long rsp = (unsigned long long)uc->uc_mcontext.gregs[REG_RSP];
    void* bt[64];
    int n = backtrace(bt, 64);

    unsigned long long hit = 0, ring = 0, tail = 0, exp = 0;
    for (unsigned long long a = rsp; a < rsp + 131072ULL; a += 8) {
        if (!is_priv(a)) continue;
        unsigned long long p = *(volatile unsigned long long*)a;
        if (dev_ok(p, &ring, &tail, &exp)) { hit = p; break; }
    }
    if (hit && !dev_addr) { dev_addr = hit; dev_tid = tid; }

    char buf[8192];
    int off = 0;
    off += snprintf(buf + off, sizeof buf - off,
                    "=== THREAD tid=%d rsp=0x%llx\n", tid, rsp);
    for (int i = 0; i < n && off < (int)sizeof buf - 32; ++i)
        off += snprintf(buf + off, sizeof buf - off, "  %llx\n",
                        (unsigned long long)(uintptr_t)bt[i]);
    if (hit)
        off += snprintf(buf + off, sizeof buf - off,
                        "  DEV=0x%llx ring=0x%llx tail=%llu exp=%llu\n",
                        hit, ring, tail, exp);
    L();
    say(buf, off);
    U();
    __sync_fetch_and_add(&handlers_done, 1);
}

/* ----- the command processor's queue ------------------------------------- */

struct cpq {
    unsigned long long addr, ring, head_addr, cmpl_addr, tail, head, seqnum;
    unsigned control, staging, error;
};

static int check_q(unsigned long long a, unsigned long long ring, struct cpq* q) {
    if (!is_priv(a) || !is_priv(a + 0x47)) return 0;
    unsigned char b[0x48];
    memcpy(b, (void*)a, sizeof b);
    unsigned long long rb, ha, ca, tl, hd, sq;
    unsigned rl, ctl, st, er;
    memcpy(&rb, b + 0x00, 8); memcpy(&ha, b + 0x08, 8); memcpy(&ca, b + 0x10, 8);
    rl = b[0x18]; memcpy(&ctl, b + 0x1c, 4);
    memcpy(&tl, b + 0x20, 8); memcpy(&st, b + 0x28, 4);
    memcpy(&hd, b + 0x30, 8); memcpy(&sq, b + 0x38, 8);
    memcpy(&er, b + 0x40, 4);
    if (rb != ring || rl != 16 || (ctl & 1) != 1) return 0;
    if (tl % 64 || hd % 64 || sq > tl / 64 || hd > tl) return 0;
    q->addr = a; q->ring = rb; q->head_addr = ha; q->cmpl_addr = ca;
    q->tail = tl; q->head = hd; q->seqnum = sq;
    q->control = ctl; q->staging = st; q->error = er;
    return 1;
}

/* The Device holds a Queue*; the queue's own `ring_base` names the ring, so a
 * queue that points at the ring we already found is the one device uses. */
static int find_q(unsigned long long plat, unsigned long long ring, struct cpq* q) {
    if (!is_mapped(plat)) return 0;
    for (int c = 0; c < 512; c += 8) {
        if (!is_mapped(plat + c)) break;
        unsigned long long cand = *(unsigned long long*)(plat + c);
        if (cand < 0x10000ULL || !is_priv(cand)) continue;
        for (unsigned long long off = 0; off < (1ULL << 20); off += 4096) {
            if (!is_priv(cand + off)) break;
            unsigned char* page = (unsigned char*)(cand + off);
            for (int i = 0; i + 8 <= 4096; i += 8) {
                unsigned long long v;
                memcpy(&v, page + i, 8);
                if (v == ring && check_q(cand + off + i, ring, q)) return 1;
            }
        }
    }
    return 0;
}

/* ----- one dump ---------------------------------------------------------- */

static int phase;
static int wd_tid;
static int wd_secs;

static void dump_all(void) {
    open_out();
    if (phase == 1) {
        char wd[96];
        int wn = snprintf(wd, sizeof wd, "=== WD tid=%d seconds=%d\n",
                          wd_tid, wd_secs);
        say(wd, wn);
    }
    DIR* d = opendir("/proc/self/task");
    char tl[2048]; int to = 0;
    int tids[64], nt = 0;
    if (d) {
        struct dirent* de;
        while ((de = readdir(d)) != NULL) {
            if (de->d_name[0] < '0' || de->d_name[0] > '9') continue;
            int t = atoi(de->d_name);
            if (nt < 64) tids[nt++] = t;
            to += snprintf(tl + to, sizeof tl - to, " %d", t);
        }
        closedir(d);
    }
    load_maps();
    L();
    char head[256];
    int ho = snprintf(head, sizeof head, "=== DUMP phase=%d threads=%d tids:%s\n",
                      phase, nt, tl);
    say(head, ho);
    U();

    dev_addr = 0;
    handlers_done = 0;
    for (int i = 0; i < nt; ++i)
        syscall(SYS_tgkill, getpid(), tids[i], SIGRTMIN + 2);
    for (int i = 0; i < 3000 && handlers_done < nt; ++i) usleep(1000);

    L();
    char buf[1024];
    int n = snprintf(buf, sizeof buf, "=== HANDLERS done=%d of %d dev=0x%llx dev_tid=%d\n",
                     handlers_done, nt, (unsigned long long)dev_addr, dev_tid);
    say(buf, n);
    U();

    if (!dev_addr) {
        L(); say("=== NO DEVICE FOUND\n", 21); U();
        return;
    }
    unsigned long long p = dev_addr;
    unsigned long long ring = *(unsigned long long*)(p + 0x158);
    unsigned long long tail = *(unsigned long long*)(p + 0x1a0);
    unsigned long long exp  = *(unsigned long long*)(p + 0x1a8);
    unsigned long long plat = *(unsigned long long*)(p + 0x8);
    struct cpq q;
    memset(&q, 0, sizeof q);
    int found = find_q(plat, ring, &q);

    L();
    int o = 0;
    o += snprintf(buf + o, sizeof buf - o,
                  "=== HOST dev=0x%llx ring=0x%llx tail=%llu tail64=%llu expected=%llu platform=0x%llx\n",
                  p, ring, tail, tail / 64, exp, plat);
    say(buf, o);
    o = 0;
    if (found) {
        unsigned long long cp = q.addr - 0x18;
        unsigned ctrl = *(unsigned*)(cp + 0x0);
        unsigned long long cyc = *(unsigned long long*)(cp + 0x10);
        unsigned eng = *(unsigned*)(cp + 0x124);
        unsigned lch = *(unsigned*)(cp + 0x128);
        unsigned cur = *(unsigned*)(cp + 0x130);
        o += snprintf(buf + o, sizeof buf - o,
                      "=== CPQ addr=0x%llx tail=%llu tail64=%llu head=%llu seqnum=%llu staging=%u control=%u error=%u\n",
                      q.addr, q.tail, q.tail / 64, q.head, q.seqnum, q.staging, q.control, q.error);
        o += snprintf(buf + o, sizeof buf - o,
                      "=== CPF ctrl=%u cycle=%llu eng=%u launch=%u cur_opcode=0x%02x\n",
                      ctrl, cyc, eng, lch, cur & 0xff);
        o += snprintf(buf + o, sizeof buf - o,
                      "=== DELTA cp_seen=%llu pending=%lld host_undelivered=%lld\n",
                      q.tail / 64, (long long)(q.tail / 64 - q.seqnum),
                      (long long)(q.tail - tail));
        for (int k = 0; k <= 4; ++k) {
            long seq = (long)q.seqnum + k;
            if (seq < 1) continue;
            unsigned long off = (unsigned long)(((seq - 1) * 64) & 0xffff);
            unsigned char b[64];
            memcpy(b, (void*)(ring + off), 64);
            o += snprintf(buf + o, sizeof buf - o,
                          "=== ENTRY seq=%ld off=0x%lx opcode=0x%02x bytes=", seq, off, b[0]);
            for (int i = 0; i < 16 && (size_t)o < sizeof buf - 8; ++i)
                o += snprintf(buf + o, sizeof buf - o, "%02x", b[i]);
            o += snprintf(buf + o, sizeof buf - o, "\n");
        }
    } else {
        o += snprintf(buf + o, sizeof buf - o, "=== CPQ NOT FOUND\n");
    }
    say(buf, o);
    o = 0;
    FILE* f = fopen("/proc/self/maps", "r");
    if (f) {
        char line[512];
        while (fgets(line, sizeof line, f)) {
            if (!strchr(line, '/')) continue;
            say("=== MAP ", 8);
            say(line, (int)strlen(line));
        }
        fclose(f);
    }
    U();
    fsync(out_fd);
    if (phase == 2) _exit(0);
}

/* ----- the watchdog ------------------------------------------------------ */

static void* watchdog(void* arg) {
    (void)arg;
    int secs = 30;
    const char* s = getenv("STALL_WATCH_SECONDS");
    if (s) secs = atoi(s);
    wd_tid = (int)syscall(SYS_gettid);
    wd_secs = secs;
    sleep(secs);
    load_maps();
    phase = 1;
    dump_all();
    sleep(1);
    load_maps();
    phase = 2;
    dump_all();
    _exit(0);
}

__attribute__((constructor)) static void wd_init(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = handler;
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    sigfillset(&sa.sa_mask);
    sigaction(SIGRTMIN + 2, &sa, NULL);
    pthread_t th;
    if (pthread_create(&th, NULL, watchdog, NULL) == 0) pthread_detach(th);
}
