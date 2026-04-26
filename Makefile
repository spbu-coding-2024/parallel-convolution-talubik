CC       = gcc
CFLAGS   = -Wall -O2 -Ilibs/stb -Isrc
CFLAGS_OMP = $(CFLAGS) -fopenmp
OBJDIR   = build
TARGET   = $(OBJDIR)/convolution

OBJS = $(OBJDIR)/main.o \
       $(OBJDIR)/image.o \
       $(OBJDIR)/convolution.o \
       $(OBJDIR)/convolution_par.o

all: $(OBJDIR) $(TARGET)

$(OBJDIR):
	mkdir -p $(OBJDIR)

$(TARGET): $(OBJS)
	$(CC) -o $@ $^ -lm -fopenmp

$(OBJDIR)/main.o: src/main.c
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/image.o: src/image/image.c
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/convolution.o: src/convolution/convolution.c
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/convolution_par.o: src/convolution/convolution_par.c
	$(CC) $(CFLAGS_OMP) -c $< -o $@

TEST_BIN = $(OBJDIR)/test_convolution
TEST_OBJ = $(OBJDIR)/test_convolution.o

$(TEST_BIN): $(TEST_OBJ) $(OBJDIR)/image.o $(OBJDIR)/convolution.o $(OBJDIR)/convolution_par.o
	$(CC) -o $@ $^ -lm -fopenmp

$(TEST_OBJ): test/test_convolution.c
	$(CC) $(CFLAGS) -c $< -o $@

test: $(OBJDIR) $(TEST_BIN)
	./$(TEST_BIN)

BENCH_BIN = $(OBJDIR)/bench
BENCH_OBJ = $(OBJDIR)/bench.o

$(BENCH_BIN): $(BENCH_OBJ) $(OBJDIR)/image.o $(OBJDIR)/convolution.o $(OBJDIR)/convolution_par.o
	$(CC) -o $@ $^ -lm -fopenmp

$(BENCH_OBJ): bench/bench.c
	$(CC) $(CFLAGS) -c $< -o $@

bench: $(OBJDIR) $(BENCH_BIN)

fmt:
	find src test -name "*.c" -o -name "*.h" | xargs clang-format -i

fmt-check:
	find src test -name "*.c" -o -name "*.h" | xargs clang-format --dry-run --Werror

clean:
	rm -rf $(OBJDIR)

.PHONY: all clean test bench fmt fmt-check
