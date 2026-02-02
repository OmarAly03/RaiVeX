CXX = riscv64-unknown-linux-gnu-g++
CC = riscv64-unknown-linux-gnu-gcc
FLAGS = -march=rv64gcv -static -O1 -g

# Include directories
INCLUDES = -Iinclude -I../../lib

# Source files (C++ version)
SRCS_CPP = run_nms.cpp src/rvv_nms.cpp src/utils.cpp

# Source files (C version)
SRCS_C = run_nms_c.c src/rvv_nms.c src/utils.c

# Output binary
TARGET = ./output_files/run_nms
TARGET_C = ./output_files/run_nms_c

# Default test parameters: batches classes spatial_dim max_boxes iou_threshold score_threshold
BATCHES ?= 1
CLASSES ?= 2
SPATIAL ?= 100
MAX_BOXES ?= 50
IOU_THRESH ?= 0.5
SCORE_THRESH ?= 0.1

.PHONY: run run-c clean onnx

# Build C++ version (default)
$(TARGET): $(SRCS_CPP)
	@mkdir -p output_files
	@$(CXX) $(FLAGS) $(INCLUDES) -o $@ $^

# Build pure C version
$(TARGET_C): $(SRCS_C)
	@mkdir -p output_files
	@$(CC) $(FLAGS) $(INCLUDES) -o $@ $^

onnx:
	@python3 create_onnx_model.py $(MAX_BOXES) $(IOU_THRESH) $(SCORE_THRESH)

run: $(TARGET) onnx
	@qemu-riscv64 -cpu rv64,v=true $(TARGET) $(BATCHES) $(CLASSES) $(SPATIAL) $(MAX_BOXES) $(IOU_THRESH) $(SCORE_THRESH)
	@python3 main.py $(BATCHES) $(CLASSES) $(SPATIAL) $(MAX_BOXES) $(IOU_THRESH) $(SCORE_THRESH)

run-c: $(TARGET_C) onnx
	@qemu-riscv64 -cpu rv64,v=true $(TARGET_C) $(BATCHES) $(CLASSES) $(SPATIAL) $(MAX_BOXES) $(IOU_THRESH) $(SCORE_THRESH)
	@python3 main.py $(BATCHES) $(CLASSES) $(SPATIAL) $(MAX_BOXES) $(IOU_THRESH) $(SCORE_THRESH)

clean:
	rm -f output_files/*

# Example usage:
# make BATCHES=2 CLASSES=3 SPATIAL=200 MAX_BOXES=100 IOU_THRESH=0.7 SCORE_THRESH=0.2 run
