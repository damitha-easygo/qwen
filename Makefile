CC      = cc
CFLAGS  = -O3 -march=native -std=c11 -Wall -Wextra
LDFLAGS = -lm -pthread

qwen: qwen.c qwen4.h
	$(CC) $(CFLAGS) -o qwen qwen.c $(LDFLAGS)

clean:
	rm -f qwen

.PHONY: clean

# Build the Docker image used by `./qwen model.bin --tools`
sandbox:
	docker build -t qwen-sandbox sandbox/

.PHONY: sandbox
