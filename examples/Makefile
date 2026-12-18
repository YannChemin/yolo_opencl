# SPDX-License-Identifier: Unlicense
#
# Build the yolocl examples against the installed library
# (lib and libyolocl-dev), or against a build tree with
#   make PKG_CONFIG_PATH=../build
# The Python example needs no build: python3 ctypes_classes.py

CC ?= cc
CFLAGS ?= -O2 -Wall -Wextra
PKG_CONFIG ?= pkg-config
LIBCFLAGS := $(shell $(PKG_CONFIG) --cflags yolocl)
LIBS := $(shell $(PKG_CONFIG) --libs yolocl)

PROGRAMS = model_classes

all: $(PROGRAMS)

%: %.c
	$(CC) $(CFLAGS) $(LIBCFLAGS) -o $@ $< $(LIBS)

clean:
	rm -f $(PROGRAMS)

.PHONY: all clean
