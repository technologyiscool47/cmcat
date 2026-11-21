.PHONY: all clean install

all: train run

train: train.c cmai.c misc.c
	gcc train.c -o train -lm -O3 -march=native -fopenmp -Wall -Wextra

run: run.c cmai.c misc.c
	gcc run.c -o run -lm -O3 -march=native -fopenmp -Wall -Wextra

clean:
	rm -f train run

install:
	cat install.txt
