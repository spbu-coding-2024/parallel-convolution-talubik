#ifndef QUEUE_H
#define QUEUE_H

#include <pthread.h>

typedef struct {
    void          **buf;
    int             capacity;
    int             head;
    int             tail;
    int             count;
    pthread_mutex_t lock;
    pthread_cond_t  not_full;
    pthread_cond_t  not_empty;
} Queue;

void  queue_init(Queue *q, int capacity);
void  queue_destroy(Queue *q);
void  queue_push(Queue *q, void *item);
void *queue_pop(Queue *q);

#endif
