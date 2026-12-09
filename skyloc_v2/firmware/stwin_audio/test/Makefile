# Tests du coeur sur PC (macOS / Linux / Windows avec MinGW) : make test
CC ?= cc
CFLAGS ?= -std=c99 -O2 -Wall -Wextra -Wshadow -Wconversion -Wno-sign-conversion

test_drone_audio: test_drone_audio.c ../core/drone_audio.c ../core/drone_audio.h
	$(CC) $(CFLAGS) -o $@ test_drone_audio.c ../core/drone_audio.c -lm

test: test_drone_audio
	./test_drone_audio

clean:
	rm -f test_drone_audio

.PHONY: test clean
