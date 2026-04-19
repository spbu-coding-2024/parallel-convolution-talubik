CC      = gcc
CFLAGS  = -Wall -O2 -Ilibs/stb -Isrc
TARGET  = convolution
OBJDIR  = obj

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

clean:
	rm -rf $(OBJDIR) $(TARGET)

.PHONY: all clean
