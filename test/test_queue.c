#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <stdint.h>

#include "pipeline/queue.h"

static int passed = 0;
static int failed = 0;

#define ASSERT(cond, msg)                                                                          \
    do {                                                                                           \
        if (cond) {                                                                                \
            printf("[PASS] %s\n", msg);                                                            \
            passed++;                                                                              \
        } else {                                                                                   \
            printf("[FAIL] %s  (line %d)\n", msg, __LINE__);                                       \
            failed++;                                                                              \
        }                                                                                          \
    } while (0)

static void test_fifo(void)
{
    Queue q;
    queue_init(&q, 16);

    for (int i = 0; i < 10; i++)
        queue_push(&q, (void *)(intptr_t)i);

    int ok = 1;
    for (int i = 0; i < 10; i++) {
        int v = (int)(intptr_t)queue_pop(&q);
        if (v != i) {
            ok = 0;
            break;
        }
    }
    ASSERT(ok, "FIFO: items come out in push order");
    ASSERT(q.count == 0, "FIFO: queue empty after all pops");

    queue_destroy(&q);
}

static void test_null_sentinel(void)
{
    Queue q;
    queue_init(&q, 4);

    queue_push(&q, (void *)(intptr_t)1);
    queue_push(&q, NULL);
    queue_push(&q, (void *)(intptr_t)2);

    ASSERT((intptr_t)queue_pop(&q) == 1, "sentinel: first item is 1");
    ASSERT(queue_pop(&q) == NULL, "sentinel: NULL pops correctly");
    ASSERT((intptr_t)queue_pop(&q) == 2, "sentinel: item after NULL is 2");

    queue_destroy(&q);
}

typedef struct {
    Queue *q;
    int    delay_ms;
} DelayedPush;

static void *delayed_push_fn(void *arg)
{
    DelayedPush    *dp = arg;
    struct timespec ts = {0, dp->delay_ms * 1000000L};
    nanosleep(&ts, NULL);
    queue_push(dp->q, (void *)(intptr_t)42);
    return NULL;
}

static void test_blocks_on_empty(void)
{
    Queue q;
    queue_init(&q, 4);

    DelayedPush dp = {&q, 50};
    pthread_t   t;
    pthread_create(&t, NULL, delayed_push_fn, &dp);

    int v = (int)(intptr_t)queue_pop(&q);
    pthread_join(t, NULL);

    ASSERT(v == 42, "blocking on empty: consumer got item after producer arrived");
    queue_destroy(&q);
}

#define OVERFLOW_CAP 4
#define OVERFLOW_TOTAL 20

typedef struct {
    Queue *q;
    int    n;
} PushN;

static void *push_n_fn(void *arg)
{
    PushN *p = arg;
    for (int i = 0; i < p->n; i++)
        queue_push(p->q, (void *)(intptr_t)(i + 1));
    return NULL;
}

static void test_blocks_on_full(void)
{
    Queue q;
    queue_init(&q, OVERFLOW_CAP);

    PushN     pn = {&q, OVERFLOW_TOTAL};
    pthread_t t;
    pthread_create(&t, NULL, push_n_fn, &pn);

    int sum = 0;
    for (int i = 0; i < OVERFLOW_TOTAL; i++)
        sum += (int)(intptr_t)queue_pop(&q);

    pthread_join(t, NULL);

    ASSERT(sum == 210, "blocking on full: all items delivered under backpressure");
    ASSERT(q.count == 0, "blocking on full: queue empty after all pops");
    queue_destroy(&q);
}

#define SPMC_N 1000
#define SPMC_WORKERS 4

typedef struct {
    Queue           *q;
    int             *seen;
    pthread_mutex_t *lock;
} ConsumerArg;

static void *spmc_consumer(void *arg)
{
    ConsumerArg *ca = arg;
    while (1) {
        void *item = queue_pop(ca->q);
        if (!item) break; /* sentinel */
        int v = (int)(intptr_t)item;
        pthread_mutex_lock(ca->lock);
        ca->seen[v]++;
        pthread_mutex_unlock(ca->lock);
    }
    return NULL;
}

static void test_spmc(void)
{
    Queue q;
    queue_init(&q, 16);

    int             seen[SPMC_N + 1] = {0};
    pthread_mutex_t lock;
    pthread_mutex_init(&lock, NULL);

    ConsumerArg ca = {&q, seen, &lock};
    pthread_t   workers[SPMC_WORKERS];
    for (int i = 0; i < SPMC_WORKERS; i++)
        pthread_create(&workers[i], NULL, spmc_consumer, &ca);

    for (int i = 1; i <= SPMC_N; i++)
        queue_push(&q, (void *)(intptr_t)i);
    for (int i = 0; i < SPMC_WORKERS; i++)
        queue_push(&q, NULL);

    for (int i = 0; i < SPMC_WORKERS; i++)
        pthread_join(workers[i], NULL);

    int ok = 1;
    for (int i = 1; i <= SPMC_N; i++)
        if (seen[i] != 1) {
            ok = 0;
            break;
        }

    ASSERT(ok, "SPMC: every item received exactly once across 4 consumers");
    pthread_mutex_destroy(&lock);
    queue_destroy(&q);
}

#define MPSC_PRODUCERS 4
#define MPSC_PER_PROD 250

typedef struct {
    Queue *q;
    int    start;
    int    count;
} ProducerArg;

static void *mpsc_producer(void *arg)
{
    ProducerArg *pa = arg;
    for (int i = 0; i < pa->count; i++)
        queue_push(pa->q, (void *)(intptr_t)(pa->start + i));
    return NULL;
}

static void test_mpsc(void)
{
    Queue q;
    queue_init(&q, 16);

    pthread_t   producers[MPSC_PRODUCERS];
    ProducerArg args[MPSC_PRODUCERS];
    int         total = MPSC_PRODUCERS * MPSC_PER_PROD;

    for (int i = 0; i < MPSC_PRODUCERS; i++) {
        args[i] = (ProducerArg){&q, i * MPSC_PER_PROD, MPSC_PER_PROD};
        pthread_create(&producers[i], NULL, mpsc_producer, &args[i]);
    }

    int *seen = calloc(total, sizeof(int));
    for (int i = 0; i < total; i++) {
        int v = (int)(intptr_t)queue_pop(&q);
        seen[v]++;
    }

    for (int i = 0; i < MPSC_PRODUCERS; i++)
        pthread_join(producers[i], NULL);

    int ok = 1;
    for (int i = 0; i < total; i++)
        if (seen[i] != 1) {
            ok = 0;
            break;
        }

    ASSERT(ok, "MPSC: every item received exactly once from 4 producers");
    free(seen);
    queue_destroy(&q);
}

#define STRESS_P 4
#define STRESS_C 4
#define STRESS_N 2000

typedef struct {
    Queue *q;
    int    base;
    int    n;
} StressProducer;
typedef struct {
    Queue           *q;
    int             *seen;
    pthread_mutex_t *lock;
    int              sentinels_left;
} StressConsumer;

static void *stress_prod(void *arg)
{
    StressProducer *p = arg;
    for (int i = 0; i < p->n; i++)
        queue_push(p->q, (void *)(intptr_t)(p->base + i + 1));
    return NULL;
}

static void *stress_cons(void *arg)
{
    StressConsumer *c    = arg;
    int             done = 0;
    while (done < STRESS_P) {
        void *item = queue_pop(c->q);
        if (!item) {
            done++;
            continue;
        }
        int v = (int)(intptr_t)item;
        pthread_mutex_lock(c->lock);
        c->seen[v]++;
        pthread_mutex_unlock(c->lock);
    }
    return NULL;
}

static void test_stress_mpmc(void)
{
    Queue q;
    queue_init(&q, 8);

    int             total = STRESS_P * STRESS_N;
    int            *seen  = calloc(total + 1, sizeof(int));
    pthread_mutex_t lock;
    pthread_mutex_init(&lock, NULL);

    pthread_t      prods[STRESS_P], cons[STRESS_C];
    StressProducer pargs[STRESS_P];
    StressConsumer carg = {&q, seen, &lock, STRESS_P};

    for (int i = 0; i < STRESS_C; i++)
        pthread_create(&cons[i], NULL, stress_cons, &carg);

    for (int i = 0; i < STRESS_P; i++) {
        pargs[i] = (StressProducer){&q, i * STRESS_N, STRESS_N};
        pthread_create(&prods[i], NULL, stress_prod, &pargs[i]);
    }

    for (int i = 0; i < STRESS_P; i++)
        pthread_join(prods[i], NULL);
    for (int i = 0; i < STRESS_C * STRESS_P; i++)
        queue_push(&q, NULL);

    for (int i = 0; i < STRESS_C; i++)
        pthread_join(cons[i], NULL);

    int ok = 1;
    for (int i = 1; i <= total; i++)
        if (seen[i] != 1) {
            ok = 0;
            break;
        }

    ASSERT(ok, "stress MPMC: no lost or duplicate items (4P x 4C x 2000)");
    free(seen);
    pthread_mutex_destroy(&lock);
    queue_destroy(&q);
}

/* ------------------------------------------------------------------ main */
int main(void)
{
    printf("=== queue tests ===\n\n");

    test_fifo();
    test_null_sentinel();
    test_blocks_on_empty();
    test_blocks_on_full();
    test_spmc();
    test_mpsc();
    test_stress_mpmc();

    printf("\n%d passed, %d failed\n", passed, failed);
    return failed > 0 ? 1 : 0;
}
