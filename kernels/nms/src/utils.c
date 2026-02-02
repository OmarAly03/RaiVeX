#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../include/defs_c.h"

/* Scalar IoU computation */
float compute_iou(const float* box1, const float* box2, int center_point_box) {
    float converted_box1[4], converted_box2[4];
    float y1_1, x1_1, y2_1, x2_1;
    float y1_2, x1_2, y2_2, x2_2;
    float inter_y1, inter_x1, inter_y2, inter_x2;
    float inter_width, inter_height, inter_area;
    float area1, area2, union_area;
    
    /* Convert to corner format if needed */
    if (center_point_box == CENTER_FORMAT) {
        convert_box_format(box1, converted_box1, CENTER_FORMAT, CORNER_FORMAT);
        convert_box_format(box2, converted_box2, CENTER_FORMAT, CORNER_FORMAT);
        box1 = converted_box1;
        box2 = converted_box2;
    }
    
    /* Extract coordinates: box format [y1, x1, y2, x2] */
    y1_1 = box1[0]; x1_1 = box1[1]; y2_1 = box1[2]; x2_1 = box1[3];
    y1_2 = box2[0]; x1_2 = box2[1]; y2_2 = box2[2]; x2_2 = box2[3];
    
    /* Compute intersection coordinates */
    inter_y1 = (y1_1 > y1_2) ? y1_1 : y1_2;
    inter_x1 = (x1_1 > x1_2) ? x1_1 : x1_2;
    inter_y2 = (y2_1 < y2_2) ? y2_1 : y2_2;
    inter_x2 = (x2_1 < x2_2) ? x2_1 : x2_2;
    
    /* Compute intersection area */
    inter_width = inter_x2 - inter_x1;
    inter_height = inter_y2 - inter_y1;
    if (inter_width < 0.0f) inter_width = 0.0f;
    if (inter_height < 0.0f) inter_height = 0.0f;
    inter_area = inter_width * inter_height;
    
    /* Compute areas of both boxes */
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1);
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2);
    
    /* Compute union area */
    union_area = area1 + area2 - inter_area;
    
    /* Compute IoU */
    if (union_area <= 0.0f) return 0.0f;
    return inter_area / union_area;
}

/* Convert box format between center and corner representations */
void convert_box_format(const float* box, float* converted_box, int from_format, int to_format) {
    float x_center, y_center, width, height;
    float y1, x1, y2, x2;
    int i;
    
    if (from_format == to_format) {
        /* No conversion needed */
        for (i = 0; i < 4; i++) {
            converted_box[i] = box[i];
        }
        return;
    }
    
    if (from_format == CENTER_FORMAT && to_format == CORNER_FORMAT) {
        /* Convert from [x_center, y_center, width, height] to [y1, x1, y2, x2] */
        x_center = box[0];
        y_center = box[1];
        width = box[2];
        height = box[3];
        
        converted_box[0] = y_center - height / 2.0f;  /* y1 */
        converted_box[1] = x_center - width / 2.0f;   /* x1 */
        converted_box[2] = y_center + height / 2.0f;  /* y2 */
        converted_box[3] = x_center + width / 2.0f;   /* x2 */
    } else if (from_format == CORNER_FORMAT && to_format == CENTER_FORMAT) {
        /* Convert from [y1, x1, y2, x2] to [x_center, y_center, width, height] */
        y1 = box[0]; x1 = box[1]; y2 = box[2]; x2 = box[3];
        
        converted_box[0] = (x1 + x2) / 2.0f;  /* x_center */
        converted_box[1] = (y1 + y2) / 2.0f;  /* y_center */
        converted_box[2] = x2 - x1;           /* width */
        converted_box[3] = y2 - y1;           /* height */
    }
}

/* Write NMS results to text file */
void write_nms_results_to_file(const char* filename, const SelectedIndex* results, size_t count) {
    FILE* file;
    size_t i;
    
    file = fopen(filename, "w");
    if (!file) {
        fprintf(stderr, "Error: Cannot open file %s for writing.\n", filename);
        return;
    }
    
    fprintf(file, "Selected indices (batch_index, class_index, box_index):\n");
    for (i = 0; i < count; i++) {
        fprintf(file, "%ld, %ld, %ld\n", 
                (long)results[i].batch_index, 
                (long)results[i].class_index, 
                (long)results[i].box_index);
    }
    
    fclose(file);
    printf("NMS results written to %s\n", filename);
}

/* Write NMS results to binary file */
void write_nms_results_binary(const char* filename, const SelectedIndex* results, size_t count) {
    FILE* file;
    size_t i;
    
    file = fopen(filename, "wb");
    if (!file) {
        fprintf(stderr, "Error: Cannot open file %s for writing.\n", filename);
        return;
    }
    
    fwrite(&count, sizeof(count), 1, file);
    
    for (i = 0; i < count; i++) {
        fwrite(&results[i].batch_index, sizeof(results[i].batch_index), 1, file);
        fwrite(&results[i].class_index, sizeof(results[i].class_index), 1, file);
        fwrite(&results[i].box_index, sizeof(results[i].box_index), 1, file);
    }
    
    fclose(file);
}
