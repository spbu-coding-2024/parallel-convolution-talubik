CC       = gcc
CFLAGS   = -Wall -O2 -Ilibs/stb -Isrc
CFLAGS_OMP = $(CFLAGS) -fopenmp
OBJDIR   = build
TARGET   = $(OBJDIR)/convolution

# Optional OpenCL GPU backend
HAVE_OPENCL := $(shell pkg-config --exists OpenCL && echo 1)
ifeq ($(HAVE_OPENCL),1)
    CFLAGS    += -DHAVE_OPENCL $(shell pkg-config --cflags OpenCL)
    OPENCL_LIBS = $(shell pkg-config --libs OpenCL)
    GPU_OBJS    = $(OBJDIR)/gpu_ctx.o $(OBJDIR)/convolution_gpu.o
else
    OPENCL_LIBS =
    GPU_OBJS    =
endif

OBJS = $(OBJDIR)/main.o \
       $(OBJDIR)/image.o \
       $(OBJDIR)/convolution.o \
       $(OBJDIR)/convolution_par.o \
       $(OBJDIR)/queue.o \
       $(OBJDIR)/pipeline.o \
       $(GPU_OBJS)

all: $(OBJDIR) $(TARGET)

$(OBJDIR):
	mkdir -p $(OBJDIR)

$(TARGET): $(OBJS)
	$(CC) -o $@ $^ -lm -fopenmp -lpthread $(OPENCL_LIBS)

$(OBJDIR)/gpu_ctx.o: src/gpu/gpu_ctx.c
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/convolution_gpu.o: src/gpu/convolution_gpu.c
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/main.o: src/main.c
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/image.o: src/image/image.c
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/convolution.o: src/convolution/convolution.c
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/convolution_par.o: src/convolution/convolution_par.c
	$(CC) $(CFLAGS_OMP) -c $< -o $@

$(OBJDIR)/queue.o: src/pipeline/queue.c
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/pipeline.o: src/pipeline/pipeline.c
	$(CC) $(CFLAGS_OMP) -c $< -o $@

TEST_BIN = $(OBJDIR)/test_convolution
TEST_OBJ = $(OBJDIR)/test_convolution.o

$(TEST_BIN): $(TEST_OBJ) $(OBJDIR)/image.o $(OBJDIR)/convolution.o $(OBJDIR)/convolution_par.o $(GPU_OBJS)
	$(CC) -o $@ $^ -lm -fopenmp $(OPENCL_LIBS)

$(TEST_OBJ): test/test_convolution.c
	$(CC) $(CFLAGS) -c $< -o $@

QUEUE_TEST_BIN = $(OBJDIR)/test_queue
QUEUE_TEST_OBJ = $(OBJDIR)/test_queue.o

$(QUEUE_TEST_BIN): $(QUEUE_TEST_OBJ) $(OBJDIR)/queue.o
	$(CC) -o $@ $^ -lpthread

$(QUEUE_TEST_OBJ): test/test_queue.c
	$(CC) $(CFLAGS) -c $< -o $@

test: $(OBJDIR) $(TEST_BIN) $(QUEUE_TEST_BIN)
	./$(TEST_BIN)
	./$(QUEUE_TEST_BIN)

BENCH_BIN = $(OBJDIR)/bench
BENCH_OBJ = $(OBJDIR)/bench.o

$(BENCH_BIN): $(BENCH_OBJ) $(OBJDIR)/image.o $(OBJDIR)/convolution.o $(OBJDIR)/convolution_par.o
	$(CC) -o $@ $^ -lm -fopenmp

$(BENCH_OBJ): bench/bench.c
	$(CC) $(CFLAGS) -c $< -o $@

bench: $(OBJDIR) $(BENCH_BIN)

PIPE_BENCH_BIN = $(OBJDIR)/pipeline_bench
PIPE_BENCH_OBJ = $(OBJDIR)/pipeline_bench.o

$(PIPE_BENCH_BIN): $(PIPE_BENCH_OBJ) $(OBJDIR)/image.o $(OBJDIR)/convolution.o \
                   $(OBJDIR)/convolution_par.o $(OBJDIR)/queue.o $(OBJDIR)/pipeline.o \
                   $(GPU_OBJS)
	$(CC) -o $@ $^ -lm -fopenmp -lpthread $(OPENCL_LIBS)

$(PIPE_BENCH_OBJ): bench/pipeline_bench.c
	$(CC) $(CFLAGS) -c $< -o $@

pipeline-bench: $(OBJDIR) $(PIPE_BENCH_BIN)

GPU_BENCH_BIN = $(OBJDIR)/gpu_bench
GPU_BENCH_OBJ = $(OBJDIR)/gpu_bench.o

$(GPU_BENCH_BIN): $(GPU_BENCH_OBJ) $(OBJDIR)/image.o $(OBJDIR)/convolution.o \
                  $(OBJDIR)/convolution_par.o $(GPU_OBJS)
	$(CC) -o $@ $^ -lm -fopenmp $(OPENCL_LIBS)

$(GPU_BENCH_OBJ): bench/gpu_bench.c
	$(CC) $(CFLAGS) -fopenmp -c $< -o $@

gpu-bench: $(OBJDIR) $(GPU_BENCH_BIN)

fmt:
	find src test -name "*.c" -o -name "*.h" | xargs clang-format -i

fmt-check:
	find src test -name "*.c" -o -name "*.h" | xargs clang-format --dry-run --Werror

clean:
	rm -rf $(OBJDIR)

.PHONY: all clean test bench pipeline-bench gpu-bench fmt fmt-check
