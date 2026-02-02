#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include "./include/defs_c.h"

/* Simple random number generator */
static unsigned int rand_seed = 42;

static float rand_float(float min, float max) {
    rand_seed = rand_seed * 1103515245 + 12345;
    float r = (float)(rand_seed % 10000) / 10000.0f;
    return min + r * (max - min);
}

int main(int argc, char* argv[]) {
    /* --- HANDLE ARGUMENTS --- */
    size_t num_batches = 1, num_classes = 2, spatial_dimension = 100;
    int64_t max_output_boxes_per_class = 50;
    float iou_threshold = 0.5f;
    float score_threshold = 0.1f;
    int center_point_box = CORNER_FORMAT;
    
    size_t boxes_size, scores_size;
    float* boxes;
    float* scores;
    FILE* boxes_file;
    FILE* scores_file;
    size_t i;
    NMSResult result_m1, result_m2, result_m4, result_m8;
    
    if (argc >= 4) {
        int batches = atoi(argv[1]);
        int classes = atoi(argv[2]);
        int spatial = atoi(argv[3]);
        
        if (batches > 0 && classes > 0 && spatial > 0) {
            num_batches = (size_t)batches;
            num_classes = (size_t)classes;
            spatial_dimension = (size_t)spatial;
        }
    }
    
    if (argc >= 5) {
        max_output_boxes_per_class = (int64_t)atoi(argv[4]);
    }
    
    if (argc >= 6) {
        iou_threshold = (float)atof(argv[5]);
    }
    
    if (argc >= 7) {
        score_threshold = (float)atof(argv[6]);
    }
    
    /* --- MEMORY ALLOCATION --- */
    boxes_size = num_batches * spatial_dimension * 4;
    scores_size = num_batches * num_classes * spatial_dimension;
    
    boxes = (float*)malloc(boxes_size * sizeof(float));
    scores = (float*)malloc(scores_size * sizeof(float));
    
    if (!boxes || !scores) {
        fprintf(stderr, "Memory allocation failed!\n");
        return 1;
    }
    
    /* --- INITIALIZE DATA --- */
    for (i = 0; i < boxes_size; i += 4) {
        float y1 = rand_float(0.0f, 100.0f);
        float x1 = rand_float(0.0f, 100.0f);
        float height = rand_float(1.0f, 20.0f);
        float width = rand_float(1.0f, 20.0f);
        
        boxes[i] = y1;
        boxes[i + 1] = x1;
        boxes[i + 2] = y1 + height;
        boxes[i + 3] = x1 + width;
    }
    
    for (i = 0; i < scores_size; i++) {
        scores[i] = rand_float(0.0f, 1.0f);
    }
    
    system("mkdir -p ./output_files");
    
    /* Write boxes to binary file */
    boxes_file = fopen("./output_files/boxes.bin", "wb");
    if (boxes_file) {
        fwrite(boxes, sizeof(float), boxes_size, boxes_file);
        fclose(boxes_file);
    }
    
    /* Write scores to binary file */
    scores_file = fopen("./output_files/scores.bin", "wb");
    if (scores_file) {
        fwrite(scores, sizeof(float), scores_size, scores_file);
        fclose(scores_file);
    }
    
    /* Run NMS with different LMUL configurations */
    result_m1 = nms_e32m1(boxes, scores, num_batches, num_classes, spatial_dimension,
                          max_output_boxes_per_class, iou_threshold, score_threshold, center_point_box);
    write_nms_results_binary("./output_files/nms_e32m1.bin", result_m1.indices, result_m1.count);
    /* Also write as scalar reference for Python comparison */
    write_nms_results_binary("./output_files/nms_scalar.bin", result_m1.indices, result_m1.count);
    printf("M1: Selected %zu boxes\n", result_m1.count);
    
    result_m2 = nms_e32m2(boxes, scores, num_batches, num_classes, spatial_dimension,
                          max_output_boxes_per_class, iou_threshold, score_threshold, center_point_box);
    write_nms_results_binary("./output_files/nms_e32m2.bin", result_m2.indices, result_m2.count);
    printf("M2: Selected %zu boxes\n", result_m2.count);
    
    result_m4 = nms_e32m4(boxes, scores, num_batches, num_classes, spatial_dimension,
                          max_output_boxes_per_class, iou_threshold, score_threshold, center_point_box);
    write_nms_results_binary("./output_files/nms_e32m4.bin", result_m4.indices, result_m4.count);
    printf("M4: Selected %zu boxes\n", result_m4.count);
    
    result_m8 = nms_e32m8(boxes, scores, num_batches, num_classes, spatial_dimension,
                          max_output_boxes_per_class, iou_threshold, score_threshold, center_point_box);
    write_nms_results_binary("./output_files/nms_e32m8.bin", result_m8.indices, result_m8.count);
    printf("M8: Selected %zu boxes\n", result_m8.count);
    
    free(boxes);
    free(scores);
    
    return 0;
}
