.PHONY: all build test clean

all: build

build:
	CGO_ENABLED=0 go build -ldflags="-s -w" -o bin/cluster-server server/main.go

test:
	python3 -m unittest discover tests

clean:
	rm -f bin/cluster-server
