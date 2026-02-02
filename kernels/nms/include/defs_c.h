#ifndef DEFS_H
#define DEFS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Box format constants */
#define CORNER_FORMAT 0  /* [y1, x1, y2, x2] */
#define CENTER_FORMAT 1  /* [x_center, y_center, width, height] */

/* Structure to hold selected indices */
typedef struct {
    int64_t batch_index;
    int64_t class_index;
    int64_t box_index;
} SelectedIndex;

/* Structure to return NMS results with static memory */
typedef struct {
    SelectedIndex* indices;
    size_t count;
} NMSResult;

/* NMS functions with different RVV configurations (static memory version) */
NMSResult nms_e32m1(
    const float* boxes, const float* scores,
    size_t num_batches, size_t num_classes, size_t spatial_dimension,
    int64_t max_output_boxes_per_class, float iou_threshold, float score_threshold,
    int center_point_box
);

NMSResult nms_e32m2(
    const float* boxes, const float* scores,
    size_t num_batches, size_t num_classes, size_t spatial_dimension,
    int64_t max_output_boxes_per_class, float iou_threshold, float score_threshold,
    int center_point_box
);

NMSResult nms_e32m4(
    const float* boxes, const float* scores,
    size_t num_batches, size_t num_classes, size_t spatial_dimension,
    int64_t max_output_boxes_per_class, float iou_threshold, float score_threshold,
    int center_point_box
);

NMSResult nms_e32m8(
    const float* boxes, const float* scores,
    size_t num_batches, size_t num_classes, size_t spatial_dimension,
    int64_t max_output_boxes_per_class, float iou_threshold, float score_threshold,
    int center_point_box
);

/* Utility functions */
void write_nms_results_to_file(const char* filename, const SelectedIndex* results, size_t count);
void write_nms_results_binary(const char* filename, const SelectedIndex* results, size_t count);
float compute_iou(const float* box1, const float* box2, int center_point_box);
void convert_box_format(const float* box, float* converted_box, int from_format, int to_format);

#ifdef __cplusplus
}
#endif

#endif
