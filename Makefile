CC      = gcc
CFLAGS  = -Wall -O2 -Ilibs/stb -Isrc
OBJDIR  = build
TARGET  = $(OBJDIR)/convolution

SRCS = src/main.c \
       src/image/image.c \
       src/convolution/convolution.c

OBJS = $(OBJDIR)/main.o \
       $(OBJDIR)/image.o \
       $(OBJDIR)/convolution.o

all: $(OBJDIR) $(TARGET)

$(OBJDIR):
	mkdir -p $(OBJDIR)

$(TARGET): $(OBJS)
	$(CC) -o $@ $^ -lm

$(OBJDIR)/main.o: src/main.c
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/image.o: src/image/image.c
	$(CC) $(CFLAGS) -c $< -o $@

$(OBJDIR)/convolution.o: src/convolution/convolution.c
	$(CC) $(CFLAGS) -c $< -o $@

TEST_BIN = $(OBJDIR)/test_convolution
TEST_OBJ = $(OBJDIR)/test_convolution.o

$(TEST_BIN): $(TEST_OBJ) $(OBJDIR)/image.o $(OBJDIR)/convolution.o
	$(CC) -o $@ $^ -lm

$(TEST_OBJ): test/test_convolution.c
	$(CC) $(CFLAGS) -c $< -o $@

test: $(OBJDIR) $(TEST_BIN)
	./$(TEST_BIN)

clean:
	rm -rf $(OBJDIR)

.PHONY: all clean test
